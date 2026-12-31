"""Declared bioreactor units and conversions into native PharmaPy source bases.

This module converts quantities, not scientific interpretations. Network columns
and kinetic targets must already use compatible reaction bases. Molecular weights
and densities remain supplied by native phases; no chemical data are inferred.
"""

import json
import re
from collections.abc import Mapping
from decimal import Context, Decimal, localcontext
from pathlib import Path
from numbers import Real

import numpy as np



# Centralize declared mass, molar, population, time, and rate-basis conversions.
def _numbers(value):
    """Read a scalar or array without coercing Boolean measurements.

    Parameters
    ----------
    value : array_like
        Values in the declared input units.

    Returns
    -------
    ndarray
        Floating values on the original basis and shape.

    Raises
    ------
    ValueError
        An entry is not a real number.
    """
    if isinstance(value, np.ndarray) and value.dtype.kind in 'iuf':
        return np.asarray(value, dtype=float)
    if not all(isinstance(item, Real) and not isinstance(item, bool)
               for item in np.asarray(value, dtype=object).flat):
        raise ValueError("conversion requires real numbers")
    return np.asarray(value, dtype=float)


class BioreactorUnitConverter:
    """Compile biological rate mappings and convert supported physical quantities.

    Class tables give the factor from each unit to the family reference:
    ``TIME`` to [s], ``VOLUME`` to [L], ``MASS`` to [g], ``MOLAR`` to [mol] and
    ``CELLS`` to [cell]. Every factor is an exact SI prefix or calendar
    definition.

    Parameters
    ----------
    definition : CultureModelDefinition, optional
        Rate-reconciled culture whose declared flux bases are compiled.
    flux_time_unit : str, optional
        Pathway LP flux time unit, ``'1/s'``, ``'1/min'``, ``'1/h'`` or
        ``'1/day'``; used when ``definition`` is None.
    flux_basis : Mapping, optional
        Pathway ``exchange`` and ``growth`` basis declarations.
    population_basis : str, optional
        ``'10^6 cell'`` (default) or ``'kgDW'`` population normalization for
        culture fluxes.

    Raises
    ------
    ValueError
        A time unit, basis declaration or population basis is unsupported or
        inconsistent.
    """

    TIME = {"s": 1., "min": 60., "h": 3600., "day": 86400.}  # [s per declared time unit]
    VOLUME = {"m3": 1000., "L": 1., "mL": 1e-3, "uL": 1e-6}  # [L per declared volume unit]
    MASS = {"kg": 1000., "g": 1., "mg": 1e-3, "ug": 1e-6, "ng": 1e-9, "pg": 1e-12}  # [g per declared mass unit]
    MOLAR = {"mol": 1., "mmol": 1e-3, "umol": 1e-6, "nmol": 1e-9, "pmol": 1e-12, "fmol": 1e-15}  # [mol per declared amount unit]
    CELLS = {"cell": 1., "10^6 cell": 1e6}  # [cell per declared population unit]

    def __init__(self, definition=None, *, flux_time_unit=None, flux_basis=None,
                 population_basis='10^6 cell'):
        """Compile the declared flux basis for one mechanism.

        Parameters
        ----------
        definition : CultureModelDefinition, optional
            Rate-reconciled culture definition.
        flux_time_unit : str, optional
            Pathway flux time unit, such as ``'1/h'``.
        flux_basis : Mapping, optional
            Pathway ``exchange`` and ``growth`` basis declarations.
        population_basis : str, optional
            ``'10^6 cell'`` or ``'kgDW'``. Default ``'10^6 cell'``.

        Raises
        ------
        ValueError
            The time unit or flux basis is unsupported or inconsistent.

        Notes
        -----
        For a pathway mechanism, ``per_second`` [1/s per flux time unit] and
        ``exchange_scale`` [mol/(kgDW time) per flux unit] are set.
        """
        self.definition = definition
        self.population_basis = population_basis
        self.expected_rate_units = {}
        if definition is not None:
            self._configure_flux_basis()
        elif flux_time_unit is not None:
            if flux_time_unit not in {'1/' + unit for unit in self.TIME}:
                raise ValueError("pathway flux_time_unit must use s, min, h, or day")
            self.per_second = 1. / self.TIME[flux_time_unit[2:]]  # [1/s per (1/declared time unit)]
            self.exchange_scale = 1.  # [mol/(kgDW time) per flux unit]
            if flux_basis is not None and not isinstance(flux_basis, Mapping):
                raise ValueError('pathway flux_basis must be a mapping')
            self.flux_basis = {} if flux_basis is None else dict(flux_basis)
            if self.flux_basis:
                if set(self.flux_basis) != {'exchange', 'growth'}:
                    raise ValueError('pathway flux_basis requires exchange and growth')
                exchange, growth = self.flux_basis['exchange'], self.flux_basis['growth']
                for declaration in (exchange, growth):
                    if not isinstance(declaration, Mapping) or declaration.get('time_unit') != flux_time_unit[2:]:
                        raise ValueError('pathway bases must agree with flux_time_unit')
                factor, _ = self.rate_basis(exchange, normalization='kgDW', time_unit=flux_time_unit[2:])  # [target rate unit / declared rate unit; unit label]
                if exchange['amount_unit'] not in self.MOLAR:
                    raise ValueError('pathway exchanges require molecular amount units')
                self.exchange_scale = factor * self.MOLAR[exchange['amount_unit']]  # [mol/(kgDW time) per flux unit]
                if not np.isfinite(self.exchange_scale) or self.exchange_scale <= 0.:
                    raise ValueError('exchange basis conversion must be finite and positive')
                if growth != dict(amount_unit='1', normalization='none', time_unit=flux_time_unit[2:]):
                    raise ValueError('pathway growth must be specific growth in the declared time unit')

    # Read and validate declared input units.
    @classmethod
    def from_inputs(cls, case, mechanism=None) -> 'BioreactorUnitConverter':
        """Read mappings or JSON paths using the same adapter as build_bioreactor.

        Parameters
        ----------
        case : Mapping or path-like
            Canonical combined declaration mapping or JSON path.
        mechanism : Mapping or path-like, optional
            Reserved to diagnose removed separate-input calls; must be None.

        Returns
        -------
        BioreactorUnitConverter
            Converter configured for the declared mechanism.

        Raises
        ------
        ValueError
            Case and mechanism disagree, or the mechanism is unsupported.
        """
        from .input_format import normalize_forward_inputs
        from .culture import CultureModelDefinition
        case = dict(case) if isinstance(case, Mapping) else json.loads(Path(case).read_text())
        _, mechanism = normalize_forward_inputs(case, mechanism)
        if mechanism['mechanism'] == 'pathway-lp':
            return cls(flux_time_unit=mechanism['flux_time_unit'],
                       flux_basis=mechanism['model'].get('flux_basis'))
        if mechanism['mechanism'] == 'configured-kinetics':
            return cls()
        if mechanism['mechanism'] != 'rate-reconciled-culture':
            raise ValueError("unsupported biological mechanism")
        model = dict(mechanism['model'], parameters=mechanism['parameters'])
        basis = 'kgDW' if mechanism['state'].get('biomass_kg') is not None else '10^6 cell'
        return cls(CultureModelDefinition.from_mapping(model), population_basis=basis)

    def validate_rate_units(self, units):
        """Require provider units to match the compiled flux basis.

        Parameters
        ----------
        units : Mapping[str, str]
            Provider output units keyed by output name.

        Raises
        ------
        ValueError
            A compiled output has a different or missing unit.
        """
        if any(units.get(name) != unit for name, unit in self.expected_rate_units.items()):
            raise ValueError("provider output units disagree with the declared flux basis")

    # Convert physical source rates and declared rate quantities.
    @classmethod
    def mass_rates(cls, amount_rates, molecular_weights, *, amount_unit, time_unit):
        """Map accepted molecular sources to native kg/s, with no change to fluxes.

        Parameters
        ----------
        amount_rates : array_like
            Species amount rates [amount_unit/time_unit].
        molecular_weights : array_like
            Molecular weights aligned with ``amount_rates`` [g/mol].
        amount_unit : str
            Key of ``MOLAR``, such as ``'mmol'``.
        time_unit : str
            Key of ``TIME``, such as ``'s'``.

        Returns
        -------
        ndarray
            Species mass rates [kg/s].

        Raises
        ------
        ValueError
            Units are unsupported, or rates and weights are nonfinite or misaligned.
        """
        if amount_unit not in cls.MOLAR or time_unit not in cls.TIME:
            raise ValueError('source rates require molecular amount and time units')
        rates = _numbers(amount_rates)  # [amount_unit/time_unit]
        weights = cls._property(molecular_weights, 'molecular_weights')  # [g/mol]
        if rates.shape != weights.shape or not np.isfinite(rates).all():
            raise ValueError('source rates and molecular weights must be finite and aligned')
        # Convert g/mol to kg per declared amount before multiplying large fluxes.
        scale = weights * (cls.MOLAR[amount_unit] / 1000.) / cls.TIME[time_unit]  # [(kg/s)/(amount_unit/time_unit)]
        with np.errstate(over='raise'):
            try:
                return rates * scale
            except FloatingPointError as error:
                raise ValueError('converted mass rates must be finite') from error

    @classmethod
    def rate_basis(cls, declaration, *, growth=False, normalization='10^6 cell', time_unit='day'):
        """Convert a rate denominator; default target is per-million-cell, per-day.

        Parameters
        ----------
        declaration : Mapping
            Basis with ``amount_unit``, ``normalization`` (``cell``, ``10^6 cell``,
            ``gDW`` or ``kgDW``) and ``time_unit``. Optional
            ``biomass_g_per_million_cells`` [g/10^6 cell] converts between cell and
            mass normalizations; ``amount_per_million_cells`` [amount_unit/10^6 cell]
            converts an amount-based growth flux to specific growth.
        growth : bool, optional
            Treat the declaration as growth. Default False.
        normalization : str, optional
            Target normalization. Default ``'10^6 cell'``.
        time_unit : str, optional
            Target time unit. Default ``'day'``.

        Returns
        -------
        tuple
            ``(factor, unit)``: multiplier from the declared to the target
            denominator [-], and the declared unit string.

        Raises
        ------
        ValueError
            A field or unit is unsupported, a required property is missing, or the
            factor is not finite and positive.
        """
        required = {"amount_unit", "normalization", "time_unit"}
        optional = {"biomass_g_per_million_cells", "amount_per_million_cells"}
        if (not isinstance(declaration, Mapping) or not required <= set(declaration)
                or set(declaration) - required - optional):
            raise ValueError("rate basis requires amount_unit, normalization and time_unit")
        unit = declaration["amount_unit"]
        if time_unit not in cls.TIME:
            raise ValueError('unsupported target time unit')
        times = {unit: cls.TIME[time_unit] / scale for unit, scale in cls.TIME.items()}  # [target time unit / declared time unit]
        if declaration["time_unit"] not in times:
            raise ValueError("rate time_unit must be s, min, h, or day")
        factor = times[declaration["time_unit"]]  # [target time unit / declared time unit]
        target = normalization
        normalization = declaration["normalization"]
        if growth and unit == "1":
            if normalization != "none" or set(declaration) != required:
                raise ValueError("specific growth requires normalization none and no content conversion")
            return factor, "1/" + declaration["time_unit"]
        if unit not in (set(cls.MOLAR) | {unit + "-C" for unit in cls.MOLAR} | set(cls.MASS)):
            raise ValueError("unsupported rate amount_unit")
        mass = {'gDW': 1., 'kgDW': 1000.}  # [gDW per declared biomass unit]
        cells = cls.CELLS  # [cell per declared population unit]
        if normalization not in mass.keys() | cells.keys() or target not in mass.keys() | cells.keys():
            raise ValueError("rate normalization must be cell, 10^6 cell, gDW, or kgDW")
        content = None
        if 'biomass_g_per_million_cells' in declaration:
            content = cls._property(declaration['biomass_g_per_million_cells'],  # [gDW/(10^6 cell)]
                                    'biomass_g_per_million_cells', scalar=True)
        if normalization in mass and target in mass:
            factor *= mass[target] / mass[normalization]
        elif normalization in cells and target in cells:
            factor *= cells[target] / cells[normalization]
        elif content is None:
            raise ValueError('conversion requires biomass_g_per_million_cells')
        else:
            factor *= (cells[target] / 1e6 * content / mass[normalization]
                       if normalization in mass else mass[target] * 1e6 / cells[normalization] / content)
        if growth:
            if target != '10^6 cell':
                raise ValueError('amount-based growth requires the per-million-cell target basis')
            content = cls._property(declaration.get('amount_per_million_cells'),  # [amount_unit/(10^6 cell)]
                                    'amount_per_million_cells', scalar=True)
            factor /= content
        elif "amount_per_million_cells" in declaration:
            raise ValueError("amount_per_million_cells is only used for growth")
        if not np.isfinite(factor) or factor <= 0.:
            raise ValueError("rate basis conversion must be finite and positive")
        return factor, f"{unit}/({normalization} {declaration['time_unit']})"

    @classmethod
    def rate_quantity(cls, quantity, target_basis, **properties):
        """Convert a positive policy scale into declared network coordinates.

        Parameters
        ----------
        quantity : Mapping
            ``{'value': float, 'basis': Mapping or None}``; a null basis means the
            value is already in network coordinates.
        target_basis : Mapping
            Declared network flux basis for the reaction group.
        **properties
            Molecular properties forwarded to ``convert``, such as
            ``molecular_weight_g_mol`` [g/mol].

        Returns
        -------
        float
            Positive scale in network flux coordinates.

        Raises
        ------
        ValueError
            The quantity is malformed or nonpositive, the target basis is missing,
            or specific growth and amount fluxes are mixed.
        """
        if not isinstance(quantity, Mapping) or set(quantity) != {'value', 'basis'}:
            raise ValueError("rate scale requires value and basis (null means source coordinates)")
        value = cls._property(quantity['value'], 'rate scale', scalar=True)  # [declared quantity unit]
        source = quantity['basis']
        if source is None:
            return value
        if (not isinstance(source, Mapping) or not isinstance(target_basis, Mapping)
                or not {'amount_unit', 'normalization', 'time_unit'} <= target_basis.keys()):
            raise ValueError("unit-bearing scales require a declared network flux basis")
        source, target = dict(source), dict(target_basis)
        # A flux scale measures the declared amount, not the growth it produces.
        source.pop('amount_per_million_cells', None)
        target.pop('amount_per_million_cells', None)
        specific = source.get('amount_unit') == target.get('amount_unit') == '1'
        if (source.get('amount_unit') == '1' or target.get('amount_unit') == '1') and not specific:
            raise ValueError("specific growth and amount flux scales are not interchangeable")
        normalization = target['normalization']
        if 'biomass_g_per_million_cells' not in source and 'biomass_g_per_million_cells' in target:
            source['biomass_g_per_million_cells'] = target['biomass_g_per_million_cells']
        left, _ = cls.rate_basis(source, growth=specific, normalization=normalization,
                                 time_unit=target['time_unit'])
        right, _ = cls.rate_basis(target, growth=specific, normalization=normalization,
                                  time_unit=target['time_unit'])
        amount = 1. if specific else cls.convert(1., source['amount_unit'], target['amount_unit'], **properties)  # [target amount unit / source amount unit]
        converted = value * left / right * amount  # [target flux-basis unit]
        if np.ndim(converted) or not np.isfinite(converted) or converted <= 0.:
            raise ValueError("converted rate scale must be a finite positive scalar")
        return converted

    # Build the explicitly configured reconciliation metric.
    def reconciliation_target_scales(self, policy, reactions):
        """Preserve a declared dimensionless residual metric across flux units.

        Parameters
        ----------
        policy : Mapping
            ``{'target_scales': {reaction: quantity}}`` for the unit-scaled policy.
        reactions : Mapping[str, str]
            Targeted reactions mapped to their basis group (``exchange``,
            ``growth`` or ``product``).

        Returns
        -------
        dict[str, float]
            Residual scale for each reaction, in its network flux coordinates.

        Raises
        ------
        ValueError
            The policy does not cover exactly the targeted reactions, or a scale
            lacks an explicit basis.
        """
        if not isinstance(policy, Mapping) or set(policy) != {'target_scales'}:
            raise ValueError('unit-scaled reconciliation requires target_scales only')
        declared = policy['target_scales']
        if not isinstance(declared, Mapping) or set(declared) != set(reactions):
            raise ValueError('target_scales must cover exactly the targeted reactions')
        scales = {}
        for reaction, group in reactions.items():
            quantity = declared[reaction]
            if not isinstance(quantity, Mapping) or quantity.get('basis') is None:
                raise ValueError('target_scales require explicit reference bases')
            properties = ({key: self.definition.product_mapping[key] for key in
                           ('molecular_weight_g_mol', 'mass_per_cmol_g')
                           if key in self.definition.product_mapping} if group == 'product' else {})
            scales[reaction] = self.rate_quantity(
                quantity, self.definition.flux_basis.get(group), **properties)
        return scales

    def reconciliation_scales(self, policy, reactions, target_floor=None):
        """Compile floors and optional normalization without assigning biology.

        Parameters
        ----------
        policy : Mapping or None
            Optional ``target_floor``, ``target_floors`` and ``internal_scale``
            quantities.
        reactions : Mapping[str, str]
            Targeted reactions mapped to their basis group.
        target_floor : float, optional
            Legacy floor in network coordinates. The fallback ``1e-6`` is the
            historical network-coordinate default for undeclared floors; it is a
            numerical regularization choice, not a biological value.

        Returns
        -------
        tuple
            ``(floors, internal_floor, internal_scale)``: per-reaction floors, the
            exchange-basis floor, and the optional internal scale (or None), all in
            network flux coordinates.

        Raises
        ------
        ValueError
            Fields are unknown, overrides reference undeclared reactions, or mixed
            physical coordinates lack an explicit ``internal_scale``.
        """
        policy = dict(policy or {})
        if set(policy) - {'target_floor', 'target_floors', 'internal_scale'}:
            raise ValueError("unknown reconciliation scaling fields")
        overrides = policy.get('target_floors', {})
        if not isinstance(overrides, Mapping) or set(overrides) - set(reactions):
            raise ValueError("target_floors must reference declared kinetic reactions")
        basis = self.definition.flux_basis
        default = {'value': 1e-6 if target_floor is None else target_floor, 'basis': None}  # [network flux units]
        internal_floor = self.rate_quantity(policy.get('target_floor', default),
                                            basis.get('exchange'))
        floors = {}
        for reaction, group in reactions.items():
            declaration = overrides.get(reaction, policy.get('target_floor'))
            floors[reaction] = (internal_floor if declaration is None else
                                self.rate_quantity(declaration, basis.get(group)))
        internal = policy.get('internal_scale')
        included = [group for reaction, group in reactions.items()
                    if reaction not in self.definition.normalization_exclusions]
        coordinates = {tuple(basis[group][key] for key in
                             ('amount_unit', 'normalization', 'time_unit'))
                       for group in included} if basis else set()
        declared = [policy.get('target_floor'), *overrides.values()]
        physical = any(item is not None and item['basis'] is not None for item in declared)
        if physical and len(coordinates) > 1 and internal is None:
            raise ValueError("mixed flux coordinates require an explicit internal_scale")
        internal = None if internal is None else self.rate_quantity(internal, basis.get('exchange'))
        return floors, internal_floor, internal

    # Resolve physical flux bases before external property conversion.
    def _configure_flux_basis(self):
        """Compile source conversions once; keep undeclared legacy bases explicit.

        Sets ``exchange_scale`` [mmol/(population day) per flux unit],
        ``growth_scale`` [1/day per flux unit], ``product_mass`` [g per product
        amount] and ``product_scale`` [product amount/(population day) per flux
        unit], plus ``expected_rate_units`` for provider outputs.

        Raises
        ------
        ValueError
            The population basis is unsupported, groups or time units disagree,
            units are unsupported, a product property is missing, or a legacy
            constant conflicts with the declared basis.
        """
        definition = self.definition
        constants, product = definition.constants, definition.product_mapping
        basis = definition.flux_basis
        if self.population_basis not in {'10^6 cell', 'kgDW'}:
            raise ValueError('unsupported population basis')
        if self.population_basis == 'kgDW' and not basis:
            raise ValueError('biomass reconciliation requires declared flux_basis')
        if not basis:
            self.exchange_scale = constants["cell_flux_to_mmol"]  # [mmol/(population day) per flux unit]
            self.growth_scale = constants.get("growth_flux_to_per_day", 1.)  # [1/day per flux unit]
            self.product_mass = float(product["molecular_weight_g_mol"])  # [g/mol]
            self.product_scale = constants["cell_product_scale"]  # [mol/(population day) per flux unit]
            return
        if set(basis) != {"exchange", "growth", "product"}:
            raise ValueError("flux_basis requires exchange, growth and product declarations")
        if constants["seconds_per_day"] != 86400.:
            raise ValueError("explicit flux bases require seconds_per_day = 86400")
        scales, units = {}, {}
        for name, declaration in basis.items():
            scales[name], units[name] = self.rate_basis(
                declaration, growth=name == "growth", normalization=self.population_basis)
        if len({item["time_unit"] for item in basis.values()}) != 1:
            raise ValueError("network flux bases must share one time unit")
        normalizations = {item["normalization"] for item in basis.values() if item["amount_unit"] != "1"}
        if len(normalizations) != 1:
            raise ValueError("network production fluxes must share one population normalization")
        molar = self.MOLAR
        exchange_unit = basis["exchange"]["amount_unit"]
        if exchange_unit not in molar:
            raise ValueError("extracellular exchange basis must use a supported molecular amount unit")
        self.exchange_scale = scales["exchange"] * (molar[exchange_unit] * 1000.)  # [mmol/(population day) per flux unit]
        self.growth_scale = scales["growth"]  # [1/day per flux unit]
        product_unit = basis["product"]["amount_unit"]
        if product_unit in self.MASS:
            self.product_mass = 1.  # [g/g]
            self.product_scale = scales["product"] * self.MASS[product_unit]  # [g/(population day) per flux unit]
        else:
            carbon = product_unit.endswith("-C")
            key = "mass_per_cmol_g" if carbon else "molecular_weight_g_mol"
            self.product_mass = float(product.get(key, 0.))  # [g/C-mol or g/mol, according to product basis]
            if not np.isfinite(self.product_mass) or self.product_mass <= 0.:
                raise ValueError(f"product basis requires positive {key}")
            self.product_scale = scales["product"] * molar[product_unit.removesuffix("-C")]  # [C-mol or mol per (population day flux unit)]
        for name, factor in (("cell_flux_to_mmol", self.exchange_scale),
                             ("growth_flux_to_per_day", self.growth_scale),
                             ("cell_product_scale", self.product_scale)):
            if not np.isfinite(factor) or factor <= 0.:
                raise ValueError("flux basis conversion must be finite and positive")
            if name in constants and not np.isclose(constants[name], factor, rtol=1e-12, atol=0.):
                raise ValueError(f"legacy {name} conflicts with declared flux_basis; remove it")
        outputs = definition.kinetic_outputs
        self.expected_rate_units = {outputs["growth"]: "1/day", outputs["death"]: "1/day",
                                    **{item["rate_output"]: "1/day" for item in definition.degradation_mappings}}
        if outputs.get("dead_removal"):
            self.expected_rate_units[outputs["dead_removal"]] = "1/day"
        for reaction, output in outputs["exchange_fluxes"].items():
            group = ("product" if reaction == product["reaction"] else
                     "growth" if reaction == outputs.get("growth_reaction") else "exchange")
            if output in self.expected_rate_units and self.expected_rate_units[output] != units[group]:
                raise ValueError("one provider output cannot represent incompatible flux bases")
            self.expected_rate_units[output] = units[group]

    @staticmethod
    def _property(value, name, *, scalar=False):
        """Validate one positive physical property used in a conversion.

        Parameters
        ----------
        value : float or array_like or None
            Property value, such as molecular weight [g/mol].
        name : str
            Property name for error messages.
        scalar : bool, optional
            Require a single value for rate scales and normalization factors.

        Returns
        -------
        float or ndarray
            Positive property on its declared basis, preserving array shape unless scalar.

        Raises
        ------
        ValueError
            The value is missing, nonfinite, nonpositive or violates the scalar requirement.
        """
        if value is None:
            raise ValueError(f"conversion requires {name}")
        try:
            value = _numbers(value)  # [property unit specified by name]
        except ValueError as error:
            raise ValueError(f'{name} requires real numbers') from error
        if not np.isfinite(value).all() or np.any(value <= 0.):
            raise ValueError(f"{name} must be finite and positive")
        if scalar:
            if value.ndim:
                raise ValueError(f"{name} must be a scalar")
            return float(value)
        return value

    # Expose the shared observation and quantity conversion boundary.
    @classmethod
    def convert(cls, value, source, target, *, molecular_weight_g_mol=None,
                mass_per_cmol_g=None, carbon_atoms=None,
                biomass_g_per_million_cells=None):
        """Convert scalars/arrays in supported units, without inferring properties.

        Supports time, volume, mass, molecular/carbon amount, cell count,
        temperature, concentrations, volume flows and amount-per-volume rates.
        Compound biological rates use ``rate_basis`` and the configured source
        mappings instead.

        Parameters
        ----------
        value : float or array_like
            Quantity in ``source`` units.
        source, target : str
            Unit strings, such as ``'mmol/L'``, ``'kg/m3'``, ``'L/h'`` or
            ``'mmol/(L h)'``. ``M``, ``mM``, ``uM`` and ``nM`` are aliases.
        molecular_weight_g_mol : float or array_like, optional
            Molecular weight [g/mol] for amount-mass conversions.
        mass_per_cmol_g : float or array_like, optional
            Mass per carbon mole [g/C-mol] for carbon-amount conversions.
        carbon_atoms : float or array_like, optional
            Carbon atoms per molecule [-].
        biomass_g_per_million_cells : float, optional
            Dry mass per million cells [g/10^6 cell].

        Returns
        -------
        float or ndarray
            Converted quantity: a float for scalar input, otherwise a new array.

        Raises
        ------
        ValueError
            Units are unsupported, a required property is missing, a temperature is
            below absolute zero, or the input or result is nonfinite.
        """
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError("source and target units must be strings")
        value = _numbers(value)  # [source unit]
        if not np.isfinite(value).all():
            raise ValueError("converted quantities must be finite")
        properties = dict(molecular_weight_g_mol=molecular_weight_g_mol,
                          mass_per_cmol_g=mass_per_cmol_g, carbon_atoms=carbon_atoms,
                          biomass_g_per_million_cells=biomass_g_per_million_cells)
        aliases = {"M": "mol/L", "mM": "mmol/L", "uM": "umol/L", "nM": "nmol/L"}
        source, target = aliases.get(source, source), aliases.get(target, target)
        rate_pattern = r'([^/]+)/\(([^ ]+) ([^ ]+)\)'
        source_rate, target_rate = re.fullmatch(rate_pattern, source), re.fullmatch(rate_pattern, target)
        temperatures = {"K", "degC", "degF"}
        if source_rate and target_rate:
            amount_s, volume_s, time_s = source_rate.groups()
            amount_t, volume_t, time_t = target_rate.groups()
            if volume_s not in cls.VOLUME or volume_t not in cls.VOLUME:
                raise ValueError('unsupported rate volume units')
            if time_s not in cls.TIME or time_t not in cls.TIME:
                raise ValueError('unsupported rate time units')
            result = cls.convert(value, amount_s + '/' + volume_s,  # [target concentration/source time]
                                 amount_t + '/' + volume_t, **properties)
            result *= cls.TIME[time_t] / cls.TIME[time_s]  # [target rate unit]
        elif source in temperatures and target in temperatures:
            kelvin = value if source == "K" else (  # [K]
                value + 273.15 if source == "degC" else (value - 32.) * 5. / 9. + 273.15)
            if np.any(kelvin < 0.):
                raise ValueError("temperature cannot be below absolute zero")
            result = kelvin if target == "K" else (  # [target temperature unit]
                kelvin - 273.15 if target == "degC" else (kelvin - 273.15) * 9. / 5. + 32.)
        elif "/" in source and "/" in target:
            left, right = source.split("/"), target.split("/")
            amounts = set(cls.MASS) | set(cls.MOLAR) | set(cls.CELLS) | {unit + '-C' for unit in cls.MOLAR}
            if (len(left) == len(right) == 2 and left[0] in cls.VOLUME and right[0] in cls.VOLUME
                    and left[1] in cls.TIME and right[1] in cls.TIME):
                result = cls.convert(value, left[0], right[0]) * cls.TIME[right[1]] / cls.TIME[left[1]]  # [target unit]
            elif (len(left) != 2 or len(right) != 2 or left[0] not in amounts or right[0] not in amounts
                    or left[1] not in cls.VOLUME or right[1] not in cls.VOLUME):
                raise ValueError("unsupported concentration units")
            else:
                result = cls.convert(value, left[0], right[0], **properties) * cls.VOLUME[right[1]] / cls.VOLUME[left[1]]  # [target unit]
        else:
            carbon = {unit + '-C': scale for unit, scale in cls.MOLAR.items()}
            families = (cls.TIME, cls.VOLUME, cls.MASS, cls.MOLAR, carbon, cls.CELLS)
            common = next((units for units in families if source in units and target in units), None)
            if common is cls.TIME and target == 's' and source != 's':
                # Scale the declared decimal before rounding to binary seconds.
                # A tolerance here could merge distinct samples on either side of a jump.
                seconds = int(cls.TIME[source])  # [s/source unit], exact integer factors
                with localcontext(Context()):
                    result = np.fromiter((Decimal(str(t)) * seconds for t in value.flat),
                                         dtype=float, count=value.size).reshape(value.shape)  # [s]
            elif common is not None:
                result = value * (common[source] / common[target])  # [target unit]
            elif ((source in cls.MOLAR and target in carbon)
                  or (source in carbon and target in cls.MOLAR)):
                count = (cls._property(carbon_atoms, 'carbon_atoms') if carbon_atoms is not None else  # [mol C/mol]
                         cls._property(molecular_weight_g_mol, 'molecular_weight_g_mol') /
                         cls._property(mass_per_cmol_g, 'mass_per_cmol_g'))
                result = (value * cls.MOLAR[source] * count / carbon[target] if source in cls.MOLAR else  # [target unit]
                          value * carbon[source] / count / cls.MOLAR[target])
            elif source in cls.MASS or target in cls.MASS:
                amount, to_mass = (source, True) if target in cls.MASS else (target, False)
                if amount in cls.MOLAR:
                    grams = cls.MOLAR[amount] * cls._property(molecular_weight_g_mol, 'molecular_weight_g_mol')  # [g per declared amount unit]
                elif amount in carbon:
                    grams = carbon[amount] * cls._property(mass_per_cmol_g, 'mass_per_cmol_g')  # [g per declared carbon-amount unit]
                elif amount in cls.CELLS:
                    grams = cls.CELLS[amount] / 1e6 * cls._property(biomass_g_per_million_cells, 'biomass_g_per_million_cells')  # [gDW per declared population unit]
                else:
                    raise ValueError(f"unsupported conversion from {source} to {target}")
                result = value * grams / cls.MASS[target] if to_mass else value * cls.MASS[source] / grams  # [target unit]
            else:
                raise ValueError(f"unsupported conversion from {source} to {target}")
        if np.shape(result) != value.shape:
            raise ValueError("conversion properties must preserve the input shape")
        if not np.isfinite(result).all():
            raise ValueError("unit conversion produced a nonfinite result")
        return float(result) if np.ndim(result) == 0 else np.array(result, copy=True)
