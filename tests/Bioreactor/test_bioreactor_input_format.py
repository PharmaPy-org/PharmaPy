"""The shared forward template preserves native model inputs and behavior."""

from .input_helpers import build_case, canonical_input, input_sections, read_input_json


import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from PharmaPy.Bioreactors import BioreactorUnitConverter, build_bioreactor
from PharmaPy.Bioreactors.input_format import normalize_forward_inputs
from PharmaPy.Bioreactors.construction import _apply_material_event


ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "examples/bioreactors"
NAMES = ("batch_ecoli_dfba", "synthetic_culture", "generic_batch", "generic_fed_batch")
CULTURE_THERMO = Path(__file__).parent / 'fixtures/synthetic_culture/inputs/thermo.json'
INPUTS = tuple(EXAMPLES / folder / 'mechanism.json' for folder in (
    'generic_batch/inputs', 'generic_fed_batch/inputs',
    'generic_chemostat/inputs', 'generic_chemostat/inputs/kinetics',
    'batch_ecoli_dfba/inputs',
    'ecoli_ye_fed_batch/reconciliation/inputs/F10',
    'ecoli_ye_fed_batch/reconciliation/inputs/F11',
    'Doyle_Exercise_4_15/inputs',
))




# Real fixture construction and independent qualification helpers.
def _load(name):
    """Read the ordered input declarations for one named example.

    Parameters
    ----------
    name : str
        Fixture name or requested property identifier.

    Returns
    -------
    list of dict
        Case, mechanism, and thermophysical mappings; units remain explicit in each input.
    """
    folder = (Path(__file__).parent / 'fixtures' if name == 'synthetic_culture' else EXAMPLES) / name / "inputs"
    return [read_input_json((folder / file))
            for file in ("case.json", "mechanism.json", "thermo.json")]


def _explicit_culture_inputs():
    """Declare a small explicit-rate culture through the normal input contract.

    Returns
    -------
    tuple
        Case and biological declarations with explicit units; the caller supplies native thermophysical properties.
    """
    case, definition, _ = _load('synthetic_culture')
    kinetics = definition['model']['kinetics']
    kinetics['flux_basis'] = {
        'exchange': dict(amount_unit='nmol', normalization='10^6 cell', time_unit='day'),
        'growth': dict(amount_unit='1', normalization='none', time_unit='day'),
        'product': dict(amount_unit='nmol', normalization='10^6 cell', time_unit='day')}
    for key in ('cell_flux_to_mmol', 'growth_flux_to_per_day', 'cell_product_scale'):
        kinetics['constants'].pop(key, None)
    units = definition['rate_provider']['output_units']
    for reaction, output in kinetics['kinetic_outputs']['exchange_fluxes'].items():
        units[output] = '1/day' if reaction == kinetics['kinetic_outputs']['growth_reaction'] else 'nmol/(10^6 cell day)'
    case['operation']['runtime']['value'] = .025
    definition['recipes'] = {case['recipe']['name']: []}
    # Fixed steps isolate the unit conversion from adaptive error-norm changes.
    case['numerics'].update(backend='fixed-step', relative_tolerance=None,
                            absolute_tolerance=None, maximum_step=None,
                            jacobian_relative_step=None, jacobian_state_scale=None)
    return case, definition
# Public-path regressions, independent balances, and failure qualification.
def test_reported_temperature_and_stock_feed_material_balance():
    case, definition, thermo = _load("synthetic_culture")
    assembly = build_case((case, definition, CULTURE_THERMO))
    phase = assembly.phase
    assert phase.temp == 298.15
    event = next(e for e in assembly.events if e["event_type"] == "stock_to_target")
    before = np.asarray(phase.mass_j).copy()
    names = list(phase.name_species)
    glucose, water = names.index("nutrient"), names.index("water")
    initial_volume = phase.vol * 1000
    # Independent calculation in grams and liters using the declared 10/100 g/L synthetic stock.
    addition = (10 * initial_volume - before[glucose] * 1000) / (100 - 10)
    _apply_material_event(phase, event, 1., "water")
    np.testing.assert_allclose(phase.vol * 1000, initial_volume + addition, rtol=1e-12)
    np.testing.assert_allclose(phase.mass_j[glucose] * 1000 / (phase.vol * 1000), 10.)
    np.testing.assert_allclose(np.sum(phase.mass_j) - np.sum(before), addition)
    for i in range(len(names)):
        if i not in (glucose, water):
            np.testing.assert_allclose(phase.mass_j[i], before[i], rtol=1e-14, atol=0.)
    after = np.asarray(phase.mass_j).copy()
    _apply_material_event(phase, event, 1., "water")
    np.testing.assert_allclose(phase.mass_j, after, atol=1e-14)


@pytest.mark.parametrize("stock", [0., 1., -1., float("nan"), 1e9])
def test_invalid_stock_is_rejected_without_changing_inventory(stock):
    case, definition, _ = _load("synthetic_culture")
    assembly = build_case((case, definition, CULTURE_THERMO))
    event = deepcopy(next(e for e in assembly.events if e["event_type"] == "stock_to_target"))
    event["concentrations_mmol_l"]["nutrient"] = stock
    before = np.asarray(assembly.phase.mass_j).copy()
    with pytest.raises(ValueError):
        _apply_material_event(assembly.phase, event, 1., "water")
    np.testing.assert_array_equal(assembly.phase.mass_j, before)


def test_all_examples_use_the_same_ordered_forward_template():
    """Require the common user setup order in every canonical example."""
    template = ROOT / "doc/online_docs/bioreactors/templates"
    case, model, thermo = [read_input_json(template / file)
                           for file in ("case.json", "mechanism.json", "thermo.json")]
    for name in NAMES:
        configured_case, configured_model, properties = _load(name)
        assert list(configured_case) == list(case)
        for field in ("biology", "numerics", "operation", "recipe"):
            expected = list(case[field])
            if field == "numerics" and "method" in configured_case[field]:
                expected.append("method")
            assert list(configured_case[field]) == expected
        expected_order = list(model)
        assert list(configured_model) == expected_order
        for field in ("model", "state"):
            assert list(configured_model[field]) == list(model[field])
        for species in properties.values():
            assert list(species) == list(next(iter(thermo.values())))


@pytest.mark.parametrize('folder', [
    'Doyle_Exercise_4_15/inputs', 'batch_ecoli_dfba/inputs',
    'ecoli_ye_fed_batch/reconciliation/inputs/F10',
    'ecoli_ye_fed_batch/reconciliation/inputs/F11',
])
def test_runnable_templates_follow_user_setup_order(folder):
    document = json.loads((EXAMPLES / folder / 'mechanism.json').read_text())
    assert list(document) == [
        'schema_version', '$comment', 'mechanism', 'operation', 'state',
        'parameters', 'model', 'network', 'rate_provider', 'transport',
        'flux_time_unit', 'recipes', 'numerical',
    ]


@pytest.mark.parametrize("name", NAMES)
def test_standard_inputs_preserve_ownership_and_reject_compiled_reentry(name):
    """Preserve input ownership and reject compiled sections at the public boundary.

    Parameters
    ----------
    name : str
        Canonical example or synthetic fixture to construct.
    """
    case, definition, _ = _load(name)
    before = deepcopy((case, definition))
    legacy_case, legacy_definition = normalize_forward_inputs(canonical_input(case, definition))
    thermo = (Path(__file__).parent / 'fixtures' if name == 'synthetic_culture' else EXAMPLES) / name / "inputs/thermo.json"
    current = build_case((case, definition, thermo))
    with pytest.raises(ValueError, match='alone'):
        build_bioreactor(legacy_case, legacy_definition, thermo)
    assert (case, definition) == before
    assert current.mechanism is not None
    if "method" in case["numerics"]:
        assert current.unit.integrator.method == case["numerics"]["method"]



@pytest.mark.parametrize("change", ["version", "inactive", "unknown", "missing"])
def test_standard_inputs_reject_unsupported_or_inactive_configuration(change):
    case, definition, _ = _load("generic_batch")
    if change == "version":
        definition["schema_version"] += 1
    elif change == "inactive":
        definition["model"]["reconciliation"]["reconciliation_relative_bound"] = 2.5
    elif change == "unknown":
        definition["model"]["misspelled_parameter"] = 1.0
    else:
        del definition["state"]["species"]
    with pytest.raises(ValueError):
        normalize_forward_inputs(canonical_input(case, definition))


def test_species_pathway_and_parameter_names_remain_user_defined(tmp_path):
    """Rename the complete provider handoff and preserve analytical growth.

    Parameters
    ----------
    tmp_path : Path
        Temporary thermodynamic declaration with the renamed species.
    """
    case, definition, thermo = _load("generic_batch")
    definition["parameters"]["rates"] = {"user_capacity": 2.0}  # [mol/(kgDW h)], unchanged capacity
    definition["model"]["pathways"]["state_ids"] = ["user_substrate"]
    definition["model"]["pathways"]["pathway_ids"] = ["user_pathway"]
    rule = definition["model"]["pathways"]["uptake_constraints"][0]
    rule.update(identifier="user_uptake", species="user_substrate", output="user_capacity")
    capacity = definition["model"]["pathways"]["rule_graph"][0]
    capacity['identifier'] = 'user_capacity'
    capacity['expression']['parameter'] = 'rates.user_capacity'
    capacity['expression']['correction']['input']['args'][0]['concentration'] = 'user_substrate'
    definition['rate_provider']['output_units'] = {'user_capacity': 'mol/(kgDW h)'}
    definition["model"]["pathways"]["pathway_bound_rules"][0].update(
        species="user_substrate", pathways=["user_pathway"])
    definition["state"]["species"]["amounts"] = {"user_substrate": 0.01}  # [mol], unchanged initial nutrient
    thermo["user_substrate"] = thermo.pop("nutrient")
    path = tmp_path / "thermo.json"
    path.write_text(json.dumps(thermo))
    assembly = build_case((case, definition, path))
    result = assembly.solve(verbose=False)[-1]
    # [kgDW]: initial 1e-4 kgDW, capacity 2 mol/(kgDW h), 10 mol/kgDW and 6 h.
    expected = 0.0001 * np.exp(2.0 / 10.0 * 6.0)
    assert result.biomass_kg_liquid0[-1] == pytest.approx(expected, rel=1e-6)






@pytest.mark.parametrize('status, values, complete', [
    ('supplied', {'nutrient': 2.}, True), ('nutrient-free', {}, True),
    ('unknown', {}, False), ('unknown', {'nutrient': 2.}, False),
    ('unspecified', {}, False),
])
def test_feed_completeness_and_strict_mode(status, values, complete):
    case, definition, _ = _load('generic_fed_batch')
    event = next(iter(definition['recipes'].values()))[0]
    event['composition'] = status
    event['concentrations']['values'] = values
    case['recipe']['require_complete_inputs'] = True
    assembly = build_case((case, definition, EXAMPLES / 'generic_fed_batch/inputs/thermo.json'))
    assert (assembly.input_audit()['feed_composition'] == 'COMPLETE') is complete
    if not complete:
        before = assembly.phase.mass_j.copy()
        with pytest.raises(ValueError, match='complete feed compositions'):
            assembly.solve()
        np.testing.assert_array_equal(assembly.phase.mass_j, before)


@pytest.mark.parametrize('status, values', [
    ('invalid', {}), ('supplied', {}), ('nutrient-free', {'nutrient': 1.}),
])
def test_inconsistent_feed_declarations_rejected(status, values):
    case, definition, _ = _load('generic_fed_batch')
    event = next(iter(definition['recipes'].values()))[0]
    event.update(composition=status, concentrations_mmol_l=values)
    with pytest.raises(ValueError):
        build_case((case, definition, EXAMPLES / 'generic_fed_batch/inputs/thermo.json'))


def test_legacy_unknown_feed_preserves_exact_material_increment():
    case, definition, _ = _load('generic_fed_batch')
    assembly = build_case((case, definition, EXAMPLES / 'generic_fed_batch/inputs/thermo.json'))
    event = deepcopy(assembly.events[0])
    event.pop('composition', None)
    initial = assembly.phase.mass_j.copy()
    _apply_material_event(assembly.phase, event, 1., 'water')
    expected = assembly.phase.mass_j.copy()
    assembly.phase.updatePhase(mass_j=initial)
    event['composition'] = 'unknown'
    _apply_material_event(assembly.phase, event, 1., 'water')
    np.testing.assert_array_equal(assembly.phase.mass_j, expected)


def test_depletion_report_does_not_label_initial_zero_as_depletion():
    """Distinguish initial absence from subsequent substrate depletion."""
    from .direct_helpers import native_case
    # Explicit Euler with k*dt=1 exhausts a first-order pool in one step.
    # This is a diagnostic fixture, not a continuous-kinetics accuracy claim.
    assembly = native_case(rate=4., step=.25, fixed=True, pulse=True)
    initial = assembly.phase.mass_j.copy()  # [kg]
    index = list(assembly.phase.name_species).index('nutrient')
    initial[index] = 0.  # [kg], zero before the scheduled nutrient addition
    assembly.phase.updatePhase(mass_j=initial)
    histories = assembly.solve()
    np.testing.assert_array_equal(histories[0].mass_j_liquid0[:, index], [0., 0.])
    np.testing.assert_allclose(histories[1].mass_j_liquid0[:, index], [.002, 0.],
                               rtol=1e-12, atol=1e-15)  # [kg], 2 g feed then Euler depletion
    final = assembly.phase.mass_j.copy()  # [kg], diagnostics must not mutate it
    report = assembly.diagnostics(histories)
    assert report['depletions'] == [dict(species='nutrient', first_depletion_time_s=1800., amount_mmol=0.)]
    np.testing.assert_array_equal(assembly.phase.mass_j, final)
    with pytest.raises(ValueError, match='depletion tolerance must be finite and nonnegative'):
        assembly.diagnostics(histories, depletion_tolerance_mmol=-1.)


def test_strict_completeness_rejects_additions_after_the_simulation():
    case, definition, _ = _load('generic_fed_batch')
    case['recipe']['require_complete_inputs'] = True
    event = next(iter(definition['recipes'].values()))[0]
    event.update(time=100., composition='unknown')
    with pytest.raises(ValueError, match='runtime|horizon'):
        build_case((case, definition, EXAMPLES / 'generic_fed_batch/inputs/thermo.json'))


def test_strict_supplied_feed_preserves_forward_solution():
    case, definition, _ = _load('generic_fed_batch')
    thermo = EXAMPLES / 'generic_fed_batch/inputs/thermo.json'
    expected = build_case((case, definition, thermo)).solve(verbose=False)
    case['recipe']['require_complete_inputs'] = True
    actual = build_case((case, definition, thermo)).solve(verbose=False)
    for reference, result in zip(expected, actual):
        np.testing.assert_array_equal(result.mass_j_liquid0, reference.mass_j_liquid0)
        np.testing.assert_array_equal(result.biomass_kg_liquid0, reference.biomass_kg_liquid0)


def test_explicit_flux_basis_preserves_equivalent_legacy_sources():
    case, explicit, _ = _load('synthetic_culture')
    case['operation']['runtime']['value'] = .025
    explicit['recipes'] = {case['recipe']['name']: []}
    units = BioreactorUnitConverter.from_inputs(canonical_input(case, explicit))
    # Legacy coefficients must describe the same basis as the current declaration.
    legacy = deepcopy(explicit)
    legacy['model']['kinetics']['flux_basis'] = {}
    legacy['model']['kinetics']['constants'].update(
        cell_flux_to_mmol=units.exchange_scale, growth_flux_to_per_day=units.growth_scale,
        cell_product_scale=units.product_scale)
    legacy['model']['kinetics']['product_mapping']['molecular_weight_g_mol'] = units.product_mass
    thermo = CULTURE_THERMO
    old = build_case((case, legacy, thermo)).solve(verbose=False)[0]
    assembly = build_case((case, explicit, thermo))
    new = assembly.solve(verbose=False)[0]
    for name in ('mass_j_liquid0', 'viable_cells_million_liquid0', 'product_g_liquid0'):
        np.testing.assert_allclose(getattr(new, name), getattr(old, name), rtol=1e-8, atol=1e-12)
    assert assembly.mechanism.audit_conservation()['flux_basis'] == 'DECLARED'


@pytest.mark.parametrize('amount, mass_factor', [
    ('nmol', 100.), ('nmol-C', 25.), ('g', 1e9),
    ('pmol', .1), ('pmol-C', .025), ('pg', .001)])
def test_product_basis_changes_only_the_declared_mass_conversion(amount, mass_factor):
    case, definition = _explicit_culture_inputs()
    thermo = CULTURE_THERMO
    reference = build_case((case, definition, thermo)).solve(verbose=False)[0]
    definition['model']['kinetics']['flux_basis']['product']['amount_unit'] = amount
    definition['rate_provider']['output_units']['product'] = f'{amount}/(10^6 cell day)'
    assembly = build_case((case, definition, thermo))
    result = assembly.solve(verbose=False)[0]
    np.testing.assert_array_equal(result.mass_j_liquid0, reference.mass_j_liquid0)
    np.testing.assert_allclose(result.product_g_liquid0, reference.product_g_liquid0 * mass_factor / 100., rtol=1e-12)


@pytest.mark.parametrize('change', ['missing_mass', 'missing_content', 'wrong_provider_units', 'conflicting_scale', 'mixed_time', 'mixed_normalization'])
def test_invalid_flux_basis_is_rejected(change):
    case, definition = _explicit_culture_inputs()
    kinetics = definition['model']['kinetics']
    if change == 'missing_mass':
        kinetics['flux_basis']['product']['amount_unit'] = 'mol-C'
        kinetics['product_mapping'].pop('mass_per_cmol_g')
    elif change == 'missing_content':
        for name in ('exchange', 'product'):
            kinetics['flux_basis'][name]['normalization'] = 'gDW'
    elif change == 'wrong_provider_units':
        definition['rate_provider']['output_units']['product'] = 'mol-C/(10^6 cell day)'
    elif change == 'conflicting_scale':
        kinetics['constants']['cell_flux_to_mmol'] = 1000.  # [mmol/(10^6 cell day) per flux unit; deliberately inconsistent conversion]
    elif change == 'mixed_time':
        kinetics['flux_basis']['product']['time_unit'] = 'h'
    else:
        kinetics['flux_basis']['product']['normalization'] = 'cell'
    with pytest.raises(ValueError):
        build_case((case, definition, CULTURE_THERMO)).solve(verbose=False)


def test_rate_basis_normalization_and_growth_content():
    _rate_basis = BioreactorUnitConverter.rate_basis
    # 1 unit/(gDW h) with 0.2 gDW per million cells = 4.8 units/(million cells day).
    declaration = dict(amount_unit='mmol', normalization='gDW', time_unit='h', biomass_g_per_million_cells=.2)
    assert _rate_basis(declaration)[0] == pytest.approx(4.8)
    # 1 nmol-C/(million cells day) divided by 2 nmol-C/million cells = 0.5/day.
    declaration = dict(amount_unit='nmol-C', normalization='10^6 cell', time_unit='day', amount_per_million_cells=2.)
    assert _rate_basis(declaration, growth=True)[0] == .5
    assert _rate_basis(dict(amount_unit='1', normalization='none', time_unit='h'), growth=True)[0] == 24.
    assert _rate_basis(dict(amount_unit='mol', normalization='cell', time_unit='s'))[0] == 86400e6


def test_compiled_pathway_provider_preserves_parameters_without_public_reentry():
    """Preserve uncorrected provider rates, parameter units and native histories."""
    case, definition, _ = _load("generic_batch")
    thermo = EXAMPLES / "generic_batch/inputs/thermo.json"
    pathways = definition["model"]["pathways"]
    # Constant capacity 2 mol/(kgDW h) is the existing synthetic batch bound.
    pathways["rule_graph"] = [{"identifier": "capacity", "expression": {
        "parameter": "rates.maximum_uptake"}}]
    definition["parameters"]["rates"]["maximum_uptake"] = 2.0  # [mol/(kgDW h)]
    pathways["uptake_constraints"] = [{
        "identifier": "nutrient_uptake", "type": "provider",
        "species": "nutrient", "output": "capacity"}]
    definition["rate_provider"] = {
        "type": "rule-graph", "identifier": "constant-capacity",
        "output_units": {"capacity": "mol/(kgDW h)"}}
    original = deepcopy((case, definition))
    baseline = build_case((case, definition, thermo))
    normalized_case, normalized_definition = normalize_forward_inputs(canonical_input(case, definition))
    assert "parameters" not in normalized_definition
    assert normalized_definition["model"]["parameters"]["rates.maximum_uptake"] == 2.0
    normalized_original = deepcopy((normalized_case, normalized_definition))
    with pytest.raises(ValueError, match='alone'):
        build_bioreactor(normalized_case, normalized_definition, thermo)
    histories = baseline.solve(verbose=False)
    assert histories
    assert (case, definition) == original
    assert (normalized_case, normalized_definition) == normalized_original


# Compare reordered and recombined declarations through the public builder.
@pytest.mark.parametrize('path', INPUTS, ids=[str(path.relative_to(EXAMPLES)) for path in INPUTS])
def test_reordered_sections_build_identical_native_objects(path):
    """Preserve native construction and input ownership in both input layouts.

    Parameters
    ----------
    path : Path
        Existing combined process input, including its declared physical units.
    """
    document = json.loads(path.read_text())
    original = deepcopy(document)
    case, definition = input_sections(document)
    assert normalize_forward_inputs(document) == normalize_forward_inputs(canonical_input(case, definition))
    # Variants intentionally share the nearest parent thermodynamic definition.
    thermo = next(candidate for parent in path.parents
                  for candidate in (parent/'thermo.json', parent/'inputs/thermo.json')
                  if candidate.exists())
    combined = build_bioreactor(canonical_input(document), thermo_path=thermo)
    separate = build_case((case, definition, thermo))
    assert type(combined.unit) is type(separate.unit)
    np.testing.assert_array_equal(combined.phase.mass_j, separate.phase.mass_j)
    np.testing.assert_array_equal(combined.time_grid, separate.time_grid)
    assert combined.events == separate.events
    assert document == original
    BioreactorUnitConverter.from_inputs(path)


@pytest.mark.parametrize('name', ['generic_batch', 'generic_fed_batch', 'generic_chemostat'])
def test_recombined_sections_preserve_histories(name):
    folder = EXAMPLES/name/'inputs'
    document = json.loads((folder/'mechanism.json').read_text())
    case, definition = input_sections(document)
    combined = build_bioreactor(canonical_input(document), thermo_path=folder/'thermo.json').solve()
    separate = build_case((case, definition, folder/'thermo.json')).solve()
    assert len(combined) == len(separate)
    for actual, expected in zip(combined, separate):
        for field in ('time', 'mass_j_liquid0', 'vessel_vol'):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize('field', ['operation', 'numerical'])
def test_missing_combined_sections_are_rejected(field):
    document = json.loads((EXAMPLES/'generic_batch/inputs/mechanism.json').read_text())
    del document[field]
    with pytest.raises(ValueError, match='combined input'):
        normalize_forward_inputs(document)


def test_combined_configuration_has_no_silent_precedence():
    """Reject competing input forms and preserve order-independent declarations."""
    document = json.loads((EXAMPLES/'generic_batch/inputs/mechanism.json').read_text())
    case, _ = input_sections(document)
    with pytest.raises(ValueError, match='alone'):
        normalize_forward_inputs(case, document)
    for key, value in [('numerics', {}), ('biology', {})]:
        invalid = dict(document, **{key: value})
        with pytest.raises(ValueError, match='unsupported'):
            normalize_forward_inputs(invalid)
    shuffled = dict(reversed(list(document.items())))
    assert normalize_forward_inputs(shuffled) == normalize_forward_inputs(document)
