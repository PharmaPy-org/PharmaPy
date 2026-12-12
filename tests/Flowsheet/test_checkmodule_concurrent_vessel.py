"""CheckModule checks a ConcurrentVessel's members in its place.

A ConcurrentVessel holds no modeling objects of its own, and its ``Inlet``
only feeds its entry member and cannot be read back, so
``check_modeling_objects`` checks each member, named
``'<node>.<member>'``, instead of the vessel. A configured system must pass
without a spurious report about the vessel, and a member that lacks an
object must still be reported, under its qualified name.

Fixtures: the reactors of ``test_flowsheet_refactored.py``, built but not
solved.
"""

import warnings

import pytest

import test_concurrent_vessel_node as node
import test_flowsheet_refactored as fr
from PharmaPy.CheckModule import check_modeling_objects
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink


@pytest.mark.unit
def test_a_concurrent_vessel_is_checked_through_its_members():
    """No report for a linked pair; an unfed member is named in another."""
    linked = ConcurrentVessel(
        {'R01': fr._continuous_reactor(), 'R02': node._fed_reactor()},
        [StreamLink('R01', 'R02')])
    unfed = ConcurrentVessel(
        {'R01': fr._continuous_reactor(), 'R02': node._fed_reactor()})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        check_modeling_objects(linked, 'CV01')

        assert not [str(warning.message) for warning in caught]

        check_modeling_objects(unfed, 'CV01')

    assert len(caught) == 1
    assert "'CV01.R02' ContinuousReactor" in str(caught[0].message)
    assert 'Inlet' in str(caught[0].message)
