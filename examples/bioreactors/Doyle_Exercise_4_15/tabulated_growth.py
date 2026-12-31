"""Example data-driven growth provider for native simulation and estimation.

Positive nodal rates are free fitted values, not evaluations of the synthetic
truth law. Piecewise-linear interpolation has no analytic derivative hook;
the existing estimator uses numerical differences. Extrapolation is rejected.
"""

from collections.abc import Mapping

import numpy as np

from PharmaPy.Bioreactors.rate_providers import RateProviderResult, register_rate_provider


# Supply growth/consumption without replacing native reactor balances.
class TabulatedGrowthProvider:
    """Interpolate specific growth and preserve a declared biomass yield.

    The zero-substrate growth rate is fixed at zero. Remaining node rates are
    ``reference_rate * exp(log_rate_parameter)`` [1/h], preserving positivity
    without clipping. The physical validity domain is the declared node range;
    coverage by training observations must be reported separately.
    """

    def __init__(self, declaration: Mapping, definition, expected_outputs) -> None:
        """Validate the table, units, species mapping and parameter ordering.

        Parameters
        ----------
        declaration : Mapping
            Nodes [g/L], substrate/biomass names, conversions [g/mmol], yield
            parameter [gDW/g substrate], reference-rate parameter [1/h] and
            ordered log-rate parameter names [-]. Only extrapolation='error'
            is supported; outputs must be growth and consumption [g/(L h)].
        definition : object
            Native definition with flattened parameter mapping.
        expected_outputs : sequence of str
            Requested named rates; ordering cannot change physical meaning.

        Raises
        ------
        ValueError
            Units, nodes, mapping, parameters or validity policy are invalid.
        FloatingPointError
            A log-rate parameter overflows or underflows its positive rate.
        """
        required = {'type', 'nodes_g_l', 'substrate', 'biomass', 'substrate_g_per_mmol',
                    'biomass_g_per_mmol', 'yield_parameter', 'reference_rate_parameter',
                    'log_rate_parameters', 'output_units', 'extrapolation'}
        if set(declaration) != required or declaration['extrapolation'] != 'error':
            raise ValueError('Tabulated growth requires its explicit fields and extrapolation=error')
        self.units = dict(declaration['output_units'])
        if (set(expected_outputs) != {'growth', 'consumption'}
                or self.units != {'growth': 'g/(L h)', 'consumption': 'g/(L h)'}):
            raise ValueError('Tabulated growth outputs must be growth/consumption in g/(L h)')
        self.nodes = np.asarray(declaration['nodes_g_l'], dtype=float)  # [g/L].
        names = tuple(declaration['log_rate_parameters'])
        if (self.nodes.ndim != 1 or len(self.nodes) < 2 or not np.isfinite(self.nodes).all()
                or self.nodes[0] != 0 or np.any(np.diff(self.nodes) <= 0)
                or len(names) != len(self.nodes)-1 or len(set(names)) != len(names)):
            raise ValueError('Nodes must increase from zero with one distinct parameter per positive node')
        self.substrate = declaration['substrate']
        self.biomass = declaration['biomass']
        if (not isinstance(self.substrate, str) or not self.substrate
                or not isinstance(self.biomass, str) or not self.biomass or self.substrate == self.biomass):
            raise ValueError('Substrate and biomass need distinct species names')
        self.substrate_conversion = float(declaration['substrate_g_per_mmol'])  # [g/mmol].
        self.biomass_conversion = float(declaration['biomass_g_per_mmol'])  # [gDW/mmol].
        self.yield_value = float(definition.parameters[declaration['yield_parameter']])  # [gDW/g substrate].
        reference = float(definition.parameters[declaration['reference_rate_parameter']])  # [1/h].
        scales = [self.substrate_conversion, self.biomass_conversion,
                  self.yield_value, reference]  # [g/mmol], [gDW/mmol], [gDW/g substrate], [1/h].
        if not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError('Conversions, yield and reference rate must be finite and positive')
        logs = np.array([definition.parameters[name] for name in names])  # [-].
        if not np.isfinite(logs).all():
            raise ValueError('Log-rate parameters must be finite')
        with np.errstate(over='raise', under='raise', invalid='raise'):
            rates = reference*np.exp(logs)  # [1/h]; underflow is a failure, not zero substitution.
        self.rates = np.concatenate(([0.], rates))  # [1/h]; exact zero-substrate physical anchor.

    def evaluate(self, snapshot, conditions: Mapping) -> RateProviderResult:
        """Evaluate named mass production at a real native state.

        Parameters
        ----------
        snapshot : object
            Native snapshot exposing named concentrations [mmol/L].
        conditions : Mapping
            Native operating conditions; this isothermal table does not model
            temperature, oxygen or other condition dependence.

        Returns
        -------
        RateProviderResult
            Biomass growth and substrate consumption [g/(L h)], preserving
            the declared yield. Metadata identifies table interpolation.

        Raises
        ------
        ValueError
            State is nonfinite, biomass negative, or substrate outside the
            declared table domain. No out-of-domain clamping is performed.
        """
        substrate = snapshot.concentrations_mmol_l[self.substrate]*self.substrate_conversion  # [g/L].
        biomass = snapshot.concentrations_mmol_l[self.biomass]*self.biomass_conversion  # [gDW/L].
        if not np.isfinite([substrate, biomass]).all() or biomass < 0:
            raise ValueError('Tabulated growth requires finite concentrations and nonnegative biomass')
        if not self.nodes[0] <= substrate <= self.nodes[-1]:
            raise ValueError('Substrate is outside the tabulated validity domain')
        specific = np.interp(substrate, self.nodes, self.rates)  # [1/h]; interpolation only, after domain check.
        growth = specific*biomass  # [gDW/(L h)].
        return RateProviderResult(
            {'growth': growth, 'consumption': -growth/self.yield_value},
            self.units, 'tabulated-growth', '1', True,
            {'derivatives': 'native finite differences', 'interpolation': 'piecewise linear'})


# Importing this example registers its factory through the existing public hook.
register_rate_provider('example-tabulated-growth', TabulatedGrowthProvider)
