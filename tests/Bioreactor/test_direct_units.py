"""Independent direct-unit conversions and missing-property failures."""

import numpy as np
import pytest
from PharmaPy.Bioreactors import BioreactorUnitConverter as Units


@pytest.mark.parametrize('value, source, target, expected, properties', [
    (2., 'h', 's', 7200., {}),
    (750., 'mL', 'm3', .00075, {}),
    (1., 'pg', 'g', 1e-12, {}),
    (3., 'pmol', 'nmol', .003, {}),
    (2., '10^6 cell', 'cell', 2e6, {}),
    (1., 'mM', 'mol/m3', 1., {}),
    (2., 'g/L', 'kg/m3', 2., {}),
    (60., 'mL/min', 'm3/s', 1e-6, {}),
    (3.6, 'g/(L h)', 'kg/(m3 s)', .001, {}),
    (1., 'mmol/(mL min)', 'kg/(m3 s)', 3., {'molecular_weight_g_mol': 180.}),
    (1e6, 'cell/mL', '10^6 cell/L', 1000., {}),
    (37., 'degC', 'K', 310.15, {}),
    (32., 'degF', 'degC', 0., {}),
    (2., 'mmol', 'g', .36, {'molecular_weight_g_mol': 180.}),
    (2., 'mmol-C', 'g', .04508, {'mass_per_cmol_g': 22.54}),
    (1., 'mol', 'mol-C', 6., {'carbon_atoms': 6.}),
    (6., 'mol-C', 'mol', 1., {'molecular_weight_g_mol': 180., 'mass_per_cmol_g': 30.}),
    (3., '10^6 cell', 'g', .6, {'biomass_g_per_million_cells': .2}),
    (1., 'mmol/L', 'mg/L', 180., {'molecular_weight_g_mol': 180.}),
])
def test_physical_conversions_and_round_trip(value, source, target, expected, properties):
    actual = Units.convert(value, source, target, **properties)
    assert actual == pytest.approx(expected)
    assert Units.convert(actual, target, source, **properties) == pytest.approx(value)


@pytest.mark.parametrize('source, target, properties', [
    ('mol', 'g', {}), ('mol-C', 'g', {}), ('cell', 'g', {}),
    ('mol', 'mol-C', {}), ('g', 's', {}), ('unknown', 'unknown', {}),
    ('mol', 'g', {'molecular_weight_g_mol': -1.}),
    ('mol-C', 'g', {'mass_per_cmol_g': float('nan')}),
    ('cell', 'kg', {'biomass_g_per_million_cells': 0.}),
    ('mol/h', 'g/s', {'molecular_weight_g_mol': 180.}),
    ('mol/(L h)', 'kg/(m3 s)', {}),
    ('g/(L fortnight)', 'kg/(m3 s)', {}),
    ('L/h', 'kg/s', {}),
    ('g/(L h)', 'kg/m3', {}),
    (None, 'g', {}),
])
def test_missing_properties_and_incompatible_units_fail(source, target, properties):
    with pytest.raises(ValueError):
        Units.convert(1., source, target, **properties)


def test_source_rates_and_basis():
    # 1 mol/min at 60 g/mol delivers 1 gram per second.
    rates = Units.mass_rates([1., -2.], [60., 30.], amount_unit='mol', time_unit='min')  # [kg/s]
    np.testing.assert_allclose(rates, [.001, -.001], rtol=1e-14, atol=0.)
    source = dict(amount_unit='mmol', normalization='gDW', time_unit='h')
    target = dict(source, amount_unit='mol', normalization='kgDW', time_unit='day')
    factor, _ = Units.rate_basis(source, normalization='kgDW')  # [gDW h/(kgDW day)], 1000 times 24
    assert factor == pytest.approx(24000.)
    assert Units.rate_quantity(dict(value=2., basis=source), target) == pytest.approx(48.)
    with pytest.raises(ValueError, match='basis'):
        Units.rate_quantity(dict(value=2., basis=source), {'amount_unit': 'mol'})


def test_conversion_rejects_coercion_and_outer_products():
    with pytest.raises(ValueError):
        Units.convert([1., True], 'h', 's')
    with pytest.raises(ValueError):
        Units.convert(1., 'mol', 'g', molecular_weight_g_mol=True)
    with pytest.raises(ValueError):
        Units.rate_quantity(dict(value=True, basis=None), None)
    with pytest.raises(ValueError):
        Units.convert(1., 'L/(h s)', 'm3/(min h)')
    for amount in (1., [[1.], [2.]]):  # [mol], neither aligns with a two-element vector
        with pytest.raises(ValueError, match='shape'):
            Units.convert(amount, 'mol', 'g', molecular_weight_g_mol=[1., 2.])


def test_rate_scale_requires_a_scalar():
    for value in ([1.], [1., 2.]):  # [-] malformed network scales
        with pytest.raises(ValueError, match='scalar'):
            Units.rate_quantity(dict(value=value, basis=None), None)


def test_mass_rate_conversion_checks_final_range():
    limit = np.finfo(float).max  # [mol/s] float64 range stress, not a process rate
    # At 1 kg/mol the converted number is unchanged. Twice that cannot fit.
    result = Units.mass_rates([limit], [1000.], amount_unit='mol', time_unit='s')  # [kg/s]
    np.testing.assert_allclose(result, [limit], rtol=np.finfo(float).eps, atol=0.)
    with pytest.raises(ValueError, match='finite'):
        Units.mass_rates([limit], [2000.], amount_unit='mol', time_unit='s')


@pytest.mark.parametrize('field', ['amount_per_million_cells', 'biomass_g_per_million_cells'])
def test_normalization_content_is_scalar(field):
    basis = dict(amount_unit='g', normalization='10^6 cell', time_unit='day')
    basis[field] = [1.]  # [g/(10^6 cell)] vector instead of a scalar
    with pytest.raises(ValueError, match='scalar'):
        Units.rate_basis(basis, growth=field == 'amount_per_million_cells')
