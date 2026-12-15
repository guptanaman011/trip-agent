"""HoldGate: a hold goes through only after the user has seen and answered a
summary of exactly those details. No model calls; these run offline."""

from datetime import datetime, timedelta

import pytest

from trip_agent.bookings import IST, HoldGate


def booking(**changes) -> dict:
    today = datetime.now(IST).date()
    details = {
        "hotel_id": "man-001",
        "check_in": (today + timedelta(days=30)).isoformat(),
        "check_out": (today + timedelta(days=32)).isoformat(),
        "guests": 2,
        "guest_name": "Asha Rao",
    }
    return details | changes


def test_hold_after_user_replies_to_summary():
    gate = HoldGate()
    gate.new_turn()
    quote = gate.propose(**booking())
    assert quote.total_price == 6800
    gate.new_turn()  # the user replies
    hold = gate.hold(**booking())
    assert hold.hold_id.startswith("hold_")
    assert hold.guests == 2


def test_no_hold_without_a_summary():
    gate = HoldGate()
    gate.new_turn()
    with pytest.raises(PermissionError, match="No hold has been proposed"):
        gate.hold(**booking())


def test_no_hold_in_the_same_turn_as_the_summary():
    gate = HoldGate()
    gate.new_turn()
    gate.propose(**booking())
    with pytest.raises(PermissionError, match="hasn't replied"):
        gate.hold(**booking())


def test_changed_details_need_a_new_summary():
    # The case the evals caught: the user changes the guest count and the
    # model tries to hold straight away.
    gate = HoldGate()
    gate.new_turn()
    gate.propose(**booking(guests=1))
    gate.new_turn()  # "actually, make it 2 guests"
    with pytest.raises(PermissionError, match="differ"):
        gate.hold(**booking(guests=2))


def test_new_summary_replaces_the_old_one():
    gate = HoldGate()
    gate.new_turn()
    gate.propose(**booking(guests=1))
    gate.new_turn()
    gate.propose(**booking(guests=2))
    gate.new_turn()  # "yes"
    with pytest.raises(PermissionError, match="differ"):
        gate.hold(**booking(guests=1))
    assert gate.hold(**booking(guests=2)).guests == 2


def test_name_case_does_not_matter():
    gate = HoldGate()
    gate.new_turn()
    gate.propose(**booking(guest_name="Asha Rao"))
    gate.new_turn()
    assert gate.hold(**booking(guest_name="asha rao")).hold_id


def test_one_confirmation_places_one_hold():
    gate = HoldGate()
    gate.new_turn()
    gate.propose(**booking())
    gate.new_turn()
    gate.hold(**booking())
    gate.new_turn()
    with pytest.raises(PermissionError, match="No hold has been proposed"):
        gate.hold(**booking())


def test_invalid_details_fail_at_the_summary():
    gate = HoldGate()
    gate.new_turn()
    yesterday = (datetime.now(IST).date() - timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="in the past"):
        gate.propose(**booking(check_in=yesterday))
