"""Hotel holds: a short reservation placed before the guest pays.

A hold blocks a room for HOLD_MINUTES so the guest can decide. It is not a
confirmed booking and takes no payment. Holds live in memory for now, so they
disappear when the process restarts.
"""

import uuid
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from trip_agent.hotels import HOTELS

HOLD_MINUTES = 15
IST = ZoneInfo("Asia/Kolkata")  # all our hotels are in India
MAX_NIGHTS = 30


class Hold(BaseModel):
    hold_id: str
    hotel_id: str
    hotel_name: str
    guest_name: str
    guests: int
    check_in: date
    check_out: date
    nights: int
    price_per_night: int
    total_price: int
    cancellation_policy: str
    expires_at: datetime


# hold_id -> Hold. Swap for a database table once holds need to survive restarts.
HOLDS: dict[str, Hold] = {}


def hold_booking(
    hotel_id: str,
    check_in: str,
    check_out: str,
    guests: int,
    guest_name: str,
) -> Hold:
    """Place a hold on a hotel. Raises ValueError when the request is invalid.

    Dates are ISO strings (YYYY-MM-DD) because that is what the model sends.
    """
    hotel = next((h for h in HOTELS if h.id == hotel_id), None)
    if hotel is None:
        raise ValueError(f"No hotel with id '{hotel_id}'. Use an id from search_hotels.")

    start = date.fromisoformat(check_in)
    end = date.fromisoformat(check_out)
    if start < datetime.now(IST).date():
        raise ValueError(f"check_in {start} is in the past.")
    nights = (end - start).days
    if nights < 1:
        raise ValueError("check_out must be at least one day after check_in.")
    if nights > MAX_NIGHTS:
        raise ValueError(f"Stays longer than {MAX_NIGHTS} nights are not supported.")

    if guests < 1:
        raise ValueError("guests must be at least 1.")
    if not guest_name.strip():
        raise ValueError("guest_name is required.")

    hold = Hold(
        hold_id=f"hold_{uuid.uuid4().hex[:8]}",
        hotel_id=hotel.id,
        hotel_name=hotel.name,
        guest_name=guest_name.strip(),
        guests=guests,
        check_in=start,
        check_out=end,
        nights=nights,
        price_per_night=hotel.price_per_night,
        total_price=nights * hotel.price_per_night,
        cancellation_policy=hotel.cancellation_policy,
        expires_at=datetime.now(IST) + timedelta(minutes=HOLD_MINUTES),
    )
    HOLDS[hold.hold_id] = hold
    return hold
