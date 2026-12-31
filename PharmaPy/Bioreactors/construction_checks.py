"""Physical construction contracts using native phase properties and metadata."""

from collections.abc import Mapping
from typing import Optional
import numpy as np
from PharmaPy.Phases_Refactored import LiquidPhase

from .BioreactorUnitConverter import BioreactorUnitConverter
from .input_format import _finite_number
from .mechanisms import DeclaredStreamDensity


# Roundoff allowances qualify redundant declarations, not measurement uncertainty.
def consistent_quantity(actual: float, expected: float, operations: int = 8) -> bool:
    """Compare redundant quantities with a scale-relative arithmetic budget.

    Parameters
    ----------
    actual, expected : float
        Quantities on the same physical unit and basis.
    operations : int, optional
        Conservative elementary-operation count [-]; eight covers two unit
        conversions, a product and comparison. Add inventory summation terms
        when the actual quantity is a sum of component masses.

    Returns
    -------
    bool
        Whether the discrepancy is within gamma_n times the larger magnitude.
        There is no absolute physical-unit floor; exact zeros agree exactly.
    """
    epsilon = np.finfo(float).eps  # [-], binary64 arithmetic precision
    fraction = operations * epsilon / (1. - operations * epsilon)  # [-], standard gamma_n bound
    scale = max(abs(actual), abs(expected))  # [same unit as inputs]
    return bool(np.isfinite([actual, expected]).all()
                and abs(actual - expected) <= fraction * scale)


def density_contract(operation: Mapping, phase: LiquidPhase) -> tuple:
    """Validate redundant initial quantities and select the density assumption.

    Parameters
    ----------
    operation : Mapping
        Initial mass [kg], volume [declared unit], carrier density [kg/L], and
        optional density declaration. Mass and species amounts are authoritative;
        volume is an independent consistency check, never silently overwritten.
    phase : LiquidPhase
        Native phase constructed from mass, composition and temperature.

    Returns
    -------
    tuple
        Optional existing density mechanism and JSON-serializable report.

    Raises
    ------
    ValueError
        Density selection is invalid or the redundant initial mass/volume
        values disagree with that density. Omission selects native-phase
        density; carrier density is never silently substituted for the mixture.
    """
    declaration = operation.get('density')
    volume_l = BioreactorUnitConverter.convert(operation['initial_volume']['value'],
                                              operation['initial_volume']['unit'], 'L')  # [L]
    mechanism = None
    if declaration is None:
        mode = 'native-phase'
        density = float(phase.getDensity()) / 1000.  # [kg/L], actual native mixture
    else:
        if not isinstance(declaration, Mapping) or declaration.get('mode') not in {'constant-mixture', 'native-phase'}:
            raise ValueError('density.mode must be constant-mixture or native-phase')
        mode = declaration['mode']
        fields = {'mode', 'value', 'unit'} if mode == 'constant-mixture' else {'mode'}
        if set(declaration) != fields:
            raise ValueError(f'density {mode} requires exactly {sorted(fields)}')
        if mode == 'constant-mixture':
            density = BioreactorUnitConverter.convert(declaration['value'], declaration['unit'], 'kg/L')  # [kg/L]
        else:
            density = float(phase.getDensity()) / 1000.  # [kg/L]; actual initial composition and temperature
    if np.ndim(density) != 0 or not np.isfinite(density) or density <= 0.:
        raise ValueError('initial mixture density must be finite, positive and scalar')
    if mode == 'constant-mixture':
        mechanism = DeclaredStreamDensity(density * 1000.)  # [kg/m3], exact L/m3 conversion
    if not consistent_quantity(float(phase.mass), volume_l * density,
                               operations=phase.num_species + 8):
        raise ValueError('initial_mass_kg must agree with initial_volume and selected density; '
                         'declare density.mode explicitly when using a constant mixture assumption')
    return mechanism, {'mode': mode, 'initial_check_density_kg_l': float(density),
                       'carrier_density_kg_l': float(operation['carrier_density_kg_l']),
                       'scope': 'initial mixture consistency; feed density is declared separately'}


def reaction_contract(declaration: Optional[Mapping], phase: LiquidPhase) -> dict:
    """Check explicitly declared reaction invariants without inventing composition.

    Parameters
    ----------
    declaration : dict or None
        Optional ``basis`` (kg/extent or mol/extent), named ``reactions`` mapping
        species to signed coefficients, and ``invariants``. Each invariant has
        ``unit``, complete ``coefficients`` [unit/kg], and ``absolute_tolerance``
        [unit/extent]. Extent denotes the independently declared reaction basis.
    phase : LiquidPhase
        Native species order and molecular weights [g/mol].

    Returns
    -------
    dict
        Passed declared-matrix residuals, or not_assessable with missing evidence.
        This is phase-only structural verification, not a kinetic trajectory check.

    Raises
    ------
    ValueError
        Declaration is malformed, a conversion or residual is nonfinite, or a complete invariant is violated.
    """
    if declaration is None:
        return {'status': 'not_assessable', 'reason': 'reaction invariants not declared',
                'scope': 'phase species only; auxiliary biological pools require separate accounting'}
    if not isinstance(declaration, Mapping) or set(declaration) != {'basis', 'reactions', 'invariants'}:
        raise ValueError('conservation requires basis, reactions and invariants')
    if declaration['basis'] not in {'kg/extent', 'mol/extent'}:
        raise ValueError('conservation basis must be kg/extent or mol/extent')
    names = tuple(phase.name_species)
    reactions, invariants = declaration['reactions'], declaration['invariants']
    if not isinstance(reactions, Mapping) or not reactions or not isinstance(invariants, Mapping) or not invariants:
        raise ValueError('conservation requires nonempty reaction and invariant mappings')
    columns = []
    for reaction, coefficients in reactions.items():
        if not isinstance(coefficients, Mapping) or not coefficients or set(coefficients) - set(names):
            raise ValueError(f'reaction {reaction} must name known phase species')
        if not all(_finite_number(value) for value in coefficients.values()):
            raise ValueError('reaction coefficients must be finite real numbers')
        values = np.asarray([coefficients.get(name, 0.) for name in names], dtype=float)  # [declared amount/extent]
        if values.shape != (len(names),) or not np.isfinite(values).all() or not np.any(values):
            raise ValueError('reaction coefficients must be finite scalars and the reaction nonzero')
        if declaration['basis'] == 'mol/extent':
            values = values * (np.asarray(phase.mw) / 1000.)  # [kg/extent] convert g/mol first
            if not np.isfinite(values).all():
                raise ValueError('converted reaction coefficients must be finite')
        columns.append(values)
    matrix = np.column_stack(columns)  # [kg/extent]
    checks = {}
    for invariant, item in invariants.items():
        if not isinstance(item, Mapping) or set(item) != {'unit', 'coefficients', 'absolute_tolerance'}:
            raise ValueError('invariants require unit, coefficients and absolute_tolerance')
        coefficients = item['coefficients']
        if not isinstance(item['unit'], str) or not item['unit'] or not isinstance(coefficients, Mapping) or set(coefficients)-set(names):
            raise ValueError('invariant units and species coefficients must be explicit')
        if not _finite_number(item['absolute_tolerance']):
            raise ValueError('invariant tolerance must be a finite real number')
        tolerance = float(item['absolute_tolerance'])  # [invariant unit/extent]
        if not np.isfinite(tolerance) or tolerance < 0.:
            raise ValueError('invariant tolerance must be finite and nonnegative')
        if not all(_finite_number(value) for value in coefficients.values()):
            raise ValueError('invariant coefficients must be finite')
        if set(coefficients) != set(names):
            checks[invariant] = {'status': 'not_assessable', 'missing_species': sorted(set(names)-set(coefficients))}
            continue
        row = np.asarray([coefficients[name] for name in names], dtype=float)  # [invariant unit/kg]
        if row.shape != (len(names),) or not np.isfinite(row).all() or not np.any(row):
            raise ValueError('invariant coefficients must be finite scalars and the invariant nonzero')
        try:
            with np.errstate(over='raise', invalid='raise'):
                residual = row @ matrix  # [invariant unit/extent]
        except FloatingPointError as error:
            raise ValueError(f'conservation residual for {invariant} must be finite') from error
        # Some BLAS implementations return nonfinite values without a signal.
        if not np.isfinite(residual).all():
            raise ValueError(f'conservation residual for {invariant} must be finite')
        if np.any(abs(residual) > tolerance):
            raise ValueError(f'declared conservation invariant {invariant} violated: {dict(zip(reactions, residual.tolist()))}')
        checks[invariant] = {'status': 'passed', 'unit': item['unit']+'/extent',
                             'residuals': dict(zip(reactions, residual.tolist()))}
    return {'status': 'passed' if all(item['status']=='passed' for item in checks.values()) else 'not_assessable',
            'scope': 'declared reaction matrix only; does not certify implemented kinetic sources', 'invariants': checks}
