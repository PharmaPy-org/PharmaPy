"""Independent direct-unit conversions and missing-property failures."""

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
