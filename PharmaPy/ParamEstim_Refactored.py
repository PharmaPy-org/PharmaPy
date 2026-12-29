"""
Parameter estimation for the refactored units.

Each experiment is a unit of its own, built for that experiment (its
temperature, its initial charge, its feed) and given an integrator that
computes sensitivities. Every iterate of the optimizer assigns the parameters
to every experiment's unit, resets it and solves it with
``eval_sens=True``; the residuals come from the result and their Jacobian
from ``result.sensitivities``, so no finite differences of whole solves are
taken. On ``JaxAssimuloBackend`` and ``CasadiBackend`` each experiment's
model is compiled once, at its first solve, and every later solve takes the
new values as declared parameters.

Everything after the model is legacy PharmaPy's own: the Levenberg-Marquardt
optimizer (``LevMarq``), the covariance, the iteration table and the plots
(``PharmaPy.ParamEstim.ParameterEstimation``), and the confidence intervals
(``PharmaPy.StatsModule.StatisticsClass``). This module only gives them the
model function they expect, ``func(params, times, *args) -> (y, sens)``,
with the sensitivities stacked column by column, as legacy CVODES runs
returned them.

Example
-------
One reactor per temperature, B and C measured::

    experiments = [
        UnitExperiment(reactor_at(temp), t_data[temp], c_data[temp],
                       measured=('mole_conc_liquid0', ['B', 'C']),
                       name=f'{temp}K')
        for temp in temperatures]

    estimation = ParameterEstimation(experiments)
    params, covariance, info = estimation.estimate()
    estimation.plot_data_model()
    estimation.statistics(alpha=0.95).get_intervals()

``UnitExperiment`` is not legacy ``PharmaPy.ParamEstim.Experiment``, which
holds ``Measurement`` objects for a model function; this one holds a unit.
"""

import contextlib
import time as clock

import numpy as np

from PharmaPy.Errors import PharmaPyTypeError, PharmaPyValueError
from PharmaPy.ParamEstim import ParameterEstimation as LegacyEstimation
from PharmaPy.Parameters import Parameters
from PharmaPy.StatsModule import StatisticsClass

# A reported time is a sample time when the two agree to rounding. The
# backends report the requested output times themselves, so only the
# rounding of their time arithmetic separates them: some thousand units in
# the last place, relative [-], or a nanosecond near t = 0 [s]. Rows of
# located events lie between sample times, farther off than that.
SAMPLE_TIME_RTOL = 1e-12  # [-]
SAMPLE_TIME_ATOL = 1e-9  # [s]

# Arguments of solve_unit that UnitExperiment.solve sets itself.
RESERVED_SOLVE_ARGUMENTS = ('runtime', 'time_grid', 'parameters', 'eval_sens')


def _as_list(value):
    """
    Return one column selector, or several, as a list.

    Parameters
    ----------
    value : int, str, sequence or numpy.ndarray
        A column index or species name, or a sequence of them.

    Returns
    -------
    list
        The entries, in order.
    """
    if isinstance(value, np.ndarray):
        return value.ravel().tolist()

    return list(value) if isinstance(value, (list, tuple)) else [value]


class UnitExperiment:
    """
    One dataset and the refactored unit that models it.

    Parameters
    ----------
    unit : MultiPhaseVessel
        Built for this experiment only, with an integrator that computes
        sensitivities: ``JaxAssimuloBackend`` (exact), ``CasadiBackend``
        (CasADi's forward sensitivities on the exact derivatives), or
        ``AssimuloBackend`` (difference quotients, much slower; it warns
        once). It is reset and solved from its initial state at every
        iterate of the estimation.
    time_data : array-like
        Sample times [s], shape ``(num_samples,)``, at or after the unit's
        start.
    y_data : array-like or None
        Measured values, shape ``(num_samples, num_columns)``, each column in
        the units of its result field, such as [kmol/m**3] for
        ``mole_conc_liquid0`` or [kg] for ``mass_j_liquid0``. None for an
        experiment that is only simulated, to make synthetic data, say.
    measured : tuple or list of tuple
        Where each measured column is in the result: ``(field, columns)``,
        with ``field`` a result field (``'mole_conc_liquid0'``,
        ``'vessel_vol'``, ...) and, for a vector field, ``columns`` its
        entries as indices or species names (``unit.name_species``).
        ``columns=None`` takes the whole field. Several pairs measure several
        fields, in order.
    name : str, optional
        Shown in tables and plots; ``ParameterEstimation`` names an unnamed
        experiment after its key or position.
    solve_kwargs : dict, optional
        More arguments for ``solve_unit``, such as ``verbose``. The time
        grid, the parameters and ``eval_sens`` are this object's.

    Attributes
    ----------
    parameters : PharmaPy.Parameters.Parameters or None
        The declaration of the unit's estimated parameters, set by
        ``ParameterEstimation``.

    Raises
    ------
    PharmaPyValueError
        If ``y_data`` has another number of rows than ``time_data``, a
        species name is not one of the unit's, or ``solve_kwargs`` holds an
        argument this object sets.

    Notes
    -----
    Unlike legacy ``PharmaPy.ParamEstim.Experiment``, every measured column
    shares one time vector, and an observation cannot be missing.
    """

    def __init__(self, unit, time_data, y_data, measured, name=None,
                 solve_kwargs=None):
        self.unit = unit
        self.time_data = np.asarray(time_data, dtype=float).reshape(-1)  # [s]
        self.name = name
        self.solve_kwargs = dict(solve_kwargs or {})

        taken = sorted(set(self.solve_kwargs) & set(RESERVED_SOLVE_ARGUMENTS))

        if taken:
            raise PharmaPyValueError(
                f"solve_kwargs cannot set {taken}: the experiment solves on "
                "its time_data with its declared parameters and "
                "sensitivities.")

        if y_data is None:
            self.y_data = None
        else:
            # Each column in its result field's units.
            y_data = np.asarray(y_data, dtype=float)

            if y_data.shape[0] != self.time_data.size:
                raise PharmaPyValueError(
                    f"y_data has {y_data.shape[0]} rows for "
                    f"{self.time_data.size} sample times.")

            self.y_data = y_data.reshape(self.time_data.size, -1)

        if (isinstance(measured, tuple) and len(measured) == 2
                and isinstance(measured[0], str)):
            measured = [measured]

        self.measured = [(field, self._columns(columns))
                         for field, columns in measured]

        self.parameters = None

    def _columns(self, columns):
        """
        Return the column indices a selector names.

        Parameters
        ----------
        columns : int, str, sequence or None
            Indices or species names; None for the whole field.

        Returns
        -------
        list of int or None

        Raises
        ------
        PharmaPyValueError
            If a name is not one of ``unit.name_species``.
        """
        if columns is None:
            return None

        names = list(getattr(self.unit, 'name_species', ()) or ())
        indices = []

        for column in _as_list(columns):
            if not isinstance(column, str):
                indices.append(int(column))
            elif column in names:
                indices.append(names.index(column))
            else:
                raise PharmaPyValueError(
                    f"{column!r} is not a species of the unit {names}.")

        return indices

    @property
    def state_names(self):
        """
        Return a label for every measured column.

        Returns
        -------
        list of str
            The species name of a column of a vector field, ``field[index]``
            past the species, and the field's name for a whole field.
        """
        names = list(getattr(self.unit, 'name_species', ()) or ())
        labels = []

        for field, columns in self.measured:
            if columns is None:
                labels.append(field)
            else:
                labels += [names[column] if column < len(names)
                           else f"{field}[{column}]" for column in columns]

        return labels

    def solve(self, values, sensitivities=True):
        """
        Solve the unit from its initial state at the given parameters.

        Parameters
        ----------
        values : array-like
            Every declared parameter, shape ``(parameters.size,)``, in the
            order and units of ``parameters.values()``.
        sensitivities : bool, optional
            Solve with ``eval_sens=True`` (default), with respect to the free
            declared parameters.

        Returns
        -------
        y : numpy.ndarray
            As ``measurements`` returns it.
        sens : numpy.ndarray
            Only with ``sensitivities``; as ``measurements`` returns it.

        Raises
        ------
        PharmaPyValueError
            If no parameters are declared yet, or as ``measurements`` raises.
        """
        if self.parameters is None:
            raise PharmaPyValueError(
                f"Experiment {self.name!r} has no declared parameters: give "
                "it to ParameterEstimation, or set its parameters.")

        self.parameters.assign(values)
        self.unit.reset()

        kwargs = dict(verbose=False)
        kwargs.update(self.solve_kwargs)

        self.unit.solve_unit(time_grid=self.time_data,
                             parameters=self.parameters,
                             eval_sens=sensitivities, **kwargs)

        return self.measurements(sensitivities)

    def _rows(self, time):
        """
        Return the result rows at the sample times.

        Parameters
        ----------
        time : numpy.ndarray
            The result's times [s]. A located event repeats its time.

        Returns
        -------
        list of int
            The last row at each sample time: after an event at that time.

        Raises
        ------
        PharmaPyValueError
            If the solve reported no point at a sample time.
        """
        rows = []

        for sample in self.time_data:
            matches = np.flatnonzero(np.isclose(time, sample,
                                                rtol=SAMPLE_TIME_RTOL,
                                                atol=SAMPLE_TIME_ATOL))

            if matches.size == 0:
                raise PharmaPyValueError(
                    f"Experiment {self.name!r}: the solve reported no point "
                    f"at t = {sample:g} s; sample times must lie between the "
                    "unit's start and the end of the solve.")

            rows.append(matches[-1])

        return rows

    @staticmethod
    def _field(values, field, kind):
        """
        Return one field of a result, or say which there are.

        Parameters
        ----------
        values : dict
            Field name to array: the result's attributes or its
            sensitivities.
        field : str
            Field asked for.
        kind : str
            What ``values`` holds, for the message.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        PharmaPyValueError
            If ``values`` has no such field.
        """
        if field not in values:
            raise PharmaPyValueError(
                f"The {kind} have no field {field!r}; they have "
                f"{sorted(values)}.")

        return np.asarray(values[field], dtype=float)

    def measurements(self, sensitivities=True):
        """
        Return the measured columns of the unit's last result.

        Parameters
        ----------
        sensitivities : bool, optional
            Also return their sensitivities (default); the unit must then
            have been solved with ``eval_sens=True``.

        Returns
        -------
        y : numpy.ndarray
            Shape ``(num_samples, num_columns)``, each column in its field's
            units, in the order of ``measured``.
        sens : numpy.ndarray
            Only with ``sensitivities``: d(y)/d(free parameter), shape
            ``(num_columns * num_samples, num_free)``, stacked column by
            column (all samples of the first column, then of the second, ...)
            as legacy ``ParameterEstimation`` reads them, each in its
            column's units per unit of its parameter.

        Raises
        ------
        PharmaPyValueError
            If a sample time or a field is missing from the result, or the
            sensitivities were taken for other parameters than the free
            declared ones.
        """
        result = self.unit.result
        rows = self._rows(np.asarray(result.time, dtype=float))

        if sensitivities:
            taken_for = list(getattr(result, 'param_names', None) or [])

            if (self.parameters is not None
                    and taken_for != self.parameters.free_names):
                raise PharmaPyValueError(
                    f"Experiment {self.name!r}: the result's sensitivities "
                    f"are with respect to {taken_for}, the free declared "
                    f"parameters are {self.parameters.free_names}.")

            fields = getattr(result, 'sensitivities', None) or {}

        values = []
        derivatives = []

        for field, columns in self.measured:
            value = self._field(vars(result), field, "results")[rows]
            value = value.reshape(len(rows), -1)

            if sensitivities:
                sens = self._field(fields, field, "sensitivities")[rows]
                sens = sens.reshape(len(rows), value.shape[1], -1)

            if columns is not None:
                value = value[:, columns]

                if sensitivities:
                    sens = sens[:, columns, :]

            values.append(value)

            if sensitivities:
                derivatives.append(sens)

        y = np.hstack(values)

        if not sensitivities:
            return y

        # (num_samples, num_columns, num_free) -> column-major rows.
        sens = np.concatenate(derivatives, axis=1)

        return y, sens.transpose(1, 0, 2).reshape(-1, sens.shape[-1])


class ParameterEstimation:
    """
    Fit parameters shared by several experiments on refactored units.

    Parameters
    ----------
    experiments : UnitExperiment, list or dict of them
        A dict names its experiments by key, a list by position (``exp_1``,
        ``exp_2``, ...), unless an experiment has a name.
    parameters : callable, optional
        ``parameters(unit) -> Parameters``, the parameters declared on each
        experiment's unit. Default ``Parameters.kinetics``: every kinetics
        object's ``concat_params``, as legacy estimation fitted them. Every
        experiment must declare the same parameters, in the same order.
    optimize_flags : sequence of bool, optional
        Which declared parameters are fitted, one flag per number; the
        others stay at their values in the first experiment's unit. Set as
        the ``free`` mask of every experiment's declaration, so that
        sensitivities are taken for the fitted parameters only. Default:
        the declarations' own ``free`` mask, all of them unless
        ``parameters`` set one.
    weight_matrix : numpy.ndarray, optional
        As legacy ``ParameterEstimation`` takes it: shape ``(num_columns,
        num_columns)``, typically the measurement variances on the diagonal,
        entry (i, j) in the product of the units of columns i and j.

    Attributes
    ----------
    experiments : list of UnitExperiment
    parameters : PharmaPy.Parameters.Parameters
        The first experiment's declaration.
    estimation : PharmaPy.ParamEstim.ParameterEstimation
        The legacy estimation. Its attributes and methods
        (``params_convg``, ``covar_params``, ``paramest_df``,
        ``plot_data_model``, ``plot_parity``, ...) are reachable on this
        object too.
    seconds : float or None
        Duration of the last ``estimate`` [s].

    Raises
    ------
    PharmaPyTypeError
        If an experiment is not a ``UnitExperiment``.
    PharmaPyValueError
        If there is no experiment, or the experiments declare other
        parameters than the first, or, without ``optimize_flags``, other
        ``free`` masks.

    Notes
    -----
    Every solve is a sensitivity solve, so the experiments' backends must
    compute sensitivities: the others refuse ``eval_sens=True`` at the first
    solve, naming those that do.
    """

    def __init__(self, experiments, parameters=None, optimize_flags=None,
                 weight_matrix=None):
        if isinstance(experiments, UnitExperiment):
            experiments = [experiments]

        if isinstance(experiments, dict):
            for name, experiment in experiments.items():
                if isinstance(experiment, UnitExperiment):
                    experiment.name = experiment.name or name

            experiments = list(experiments.values())

        self.experiments = list(experiments)

        if not self.experiments:
            raise PharmaPyValueError("Give at least one experiment.")

        for experiment in self.experiments:
            if not isinstance(experiment, UnitExperiment):
                raise PharmaPyTypeError(
                    "experiments must be PharmaPy.ParamEstim_Refactored."
                    f"UnitExperiment, not {type(experiment).__name__}; "
                    "legacy PharmaPy.ParamEstim.Experiment goes to legacy "
                    "PharmaPy.ParamEstim.ParameterEstimation.")

        for index, experiment in enumerate(self.experiments):
            experiment.name = experiment.name or f"exp_{index + 1}"

        declare = Parameters.kinetics if parameters is None else parameters

        for experiment in self.experiments:
            experiment.parameters = declare(experiment.unit)

        first = self.experiments[0].parameters

        for experiment in self.experiments[1:]:
            if experiment.parameters.names != first.names:
                raise PharmaPyValueError(
                    f"Experiment {experiment.name!r} declares "
                    f"{experiment.parameters.names}, the first "
                    f"{first.names}. Every experiment has to declare the "
                    "same parameters.")

        if optimize_flags is None:
            flags = first.free

            for experiment in self.experiments[1:]:
                if not np.array_equal(experiment.parameters.free, flags):
                    raise PharmaPyValueError(
                        f"Experiment {experiment.name!r} frees "
                        f"{experiment.parameters.free_names}, the first "
                        f"{first.free_names}. Give optimize_flags, or free "
                        "the same parameters in every experiment.")
        else:
            for experiment in self.experiments:
                experiment.parameters.free = optimize_flags

            flags = first.free

        self.parameters = first

        names = [experiment.name for experiment in self.experiments]
        many = len(self.experiments) > 1

        x_data = {name: experiment.time_data
                  for name, experiment in zip(names, self.experiments)}
        y_data = {name: experiment.y_data
                  for name, experiment in zip(names, self.experiments)}
        args = {name: (index,) for index, name in enumerate(names)}

        self.estimation = LegacyEstimation(
            self.model, first.values(),
            x_data if many else self.experiments[0].time_data,
            y_data if many else self.experiments[0].y_data,
            args_fun=args if many else (0,),
            optimize_flags=list(flags),
            weight_matrix=weight_matrix,
            name_params=first.names,
            name_states=self.experiments[0].state_names)

        self.seconds = None

    def model(self, params, times, index):
        """
        Solve one experiment: the model function legacy estimation calls.

        Parameters
        ----------
        params : numpy.ndarray
            Every declared parameter, shape ``(parameters.size,)``, in the
            declaration's order and units.
        times : numpy.ndarray
            The experiment's sample times [s], as legacy passes them; the
            experiment's own ``time_data`` are used.
        index : int
            Position of the experiment.

        Returns
        -------
        y, sens : numpy.ndarray
            As ``UnitExperiment.measurements`` returns them.
        """
        return self.experiments[index].solve(params)

    def estimate(self, optim_options=None, method='LM', verbose=True):
        """
        Run the optimizer and leave every unit solved at the fit.

        Parameters
        ----------
        optim_options : dict, optional
            Options of the optimizer, such as LM's ``eps_1`` and ``eps_2``
            [-]; see legacy ``ParameterEstimation.optimize_fn``.
        method : str or callable, optional
            Optimizer, ``'LM'`` (Levenberg-Marquardt) by default; as legacy
            ``optimize_fn`` takes it.
        verbose : bool, optional
            Print the iterations and the duration.

        Returns
        -------
        params : numpy.ndarray
            Fitted parameters, shape ``(num_fitted,)``, in their declared
            units.
        covariance : numpy.ndarray
            Their covariance, shape ``(num_fitted, num_fitted)``, entry
            (i, j) in the product of the units of parameters i and j.
        info : dict
            The optimizer's report, as legacy ``optimize_fn`` returns it.

        Notes
        -----
        The fitted values are left assigned to every experiment's unit, and
        each unit is solved at them again with sensitivities, because the
        optimizer's last solve may have been a step it rejected.

        Between the optimizer's solves only the declared parameters change,
        so a compiled model (``JaxAssimuloBackend``, ``CasadiBackend``) is
        compared with its unit at the unit's first solve of the estimation
        only (``compared_once``), not before every solve. A number changed
        before ``estimate`` is still found then.
        """
        backends = {id(experiment.unit.integrator): experiment.unit.integrator
                    for experiment in self.experiments}

        with contextlib.ExitStack() as stack:
            for backend in backends.values():
                if hasattr(backend, 'compared_once'):
                    stack.enter_context(backend.compared_once())

            tic = clock.perf_counter()  # [s]

            result = self.estimation.optimize_fn(optim_options=optim_options,
                                                 method=method,
                                                 verbose=verbose)

            self.seconds = clock.perf_counter() - tic  # [s]

            if verbose:
                print(f"Optimization time: {self.seconds:.2e} s.")

            fitted = self.estimation.reconstruct_params(
                self.estimation.params_convg)

            for experiment in self.experiments:
                experiment.solve(fitted)

        return result

    def statistics(self, alpha=0.95):
        """
        Return legacy statistics of the fit.

        Parameters
        ----------
        alpha : float, optional
            Confidence level in (0, 1) [-] of the intervals and regions.

        Returns
        -------
        PharmaPy.StatsModule.StatisticsClass
            With ``get_intervals``, ``confidence_regions`` and the rest.
        """
        return StatisticsClass(self.estimation, alpha=alpha)

    def __getattr__(self, name):
        """
        Return an attribute of the legacy estimation.

        Parameters
        ----------
        name : str
            Attribute this object lacks.

        Returns
        -------
        object
            ``self.estimation``'s attribute of that name.

        Raises
        ------
        AttributeError
            If neither has it, or for ``estimation`` itself before it
            exists.
        """
        if name == 'estimation':
            raise AttributeError(name)

        return getattr(self.estimation, name)
