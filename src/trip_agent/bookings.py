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


class Quote(BaseModel):
    """What a hold would be, before it is placed. Shown to the user to confirm."""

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


def quote_hold(
    hotel_id: str,
    check_in: str,
    check_out: str,
    guests: int,
    guest_name: str,
) -> Quote:
    """Check a hold request and price it, without placing it.

    Raises ValueError when the request is invalid. Dates are ISO strings
    (YYYY-MM-DD) because that is what the model sends.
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

    return Quote(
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
    )


def hold_booking(
    hotel_id: str,
    check_in: str,
    check_out: str,
    guests: int,
    guest_name: str,
) -> Hold:
    """Place a hold on a hotel. Raises ValueError when the request is invalid.

    This places the hold unconditionally. In a chat, HoldGate decides whether
    the user has confirmed it first.
    """
    quote = quote_hold(hotel_id, check_in, check_out, guests, guest_name)
    hold = Hold(
        hold_id=f"hold_{uuid.uuid4().hex[:8]}",
        expires_at=datetime.now(IST) + timedelta(minutes=HOLD_MINUTES),
        **quote.model_dump(),
    )
    HOLDS[hold.hold_id] = hold
    return hold


def _key(quote: Quote) -> tuple:
    """The details a user confirms. Name case doesn't matter; everything else does."""
    return (quote.hotel_id, quote.check_in, quote.check_out, quote.guests, quote.guest_name.lower())


class HoldGate:
    """Makes sure a hold is placed only after the user has confirmed it.

    The prompt asks the model to sum up a hold and wait for a yes, but a prompt
    rule can be skipped (the evals caught it happening). This enforces the part
    code can check: hold_booking runs only if propose_hold returned a quote with
    exactly the same details in an earlier turn, so the user has seen those
    details and replied since. Whether that reply was a yes is still the
    model's call; code can't read intent.

    One gate per conversation. Call new_turn() when a user message arrives.
    """

    def __init__(self) -> None:
        self.turn = 0
        self.quote: Quote | None = None  # the latest quote shown to the user
        self.quote_turn = 0

    def new_turn(self) -> None:
        self.turn += 1

    def propose(self, **arguments) -> Quote:
        """Price a hold and remember it as the one awaiting confirmation."""
        quote = quote_hold(**arguments)
        self.quote, self.quote_turn = quote, self.turn
        return quote

    def hold(self, **arguments) -> Hold:
        """Place the hold if it matches a quote the user has had a chance to answer."""
        wanted = quote_hold(**arguments)  # also validates the arguments
        if self.quote is None:
            raise PermissionError(
                "No hold has been proposed. Call propose_hold, show the user the "
                "summary and wait for them to say yes."
            )
        if _key(wanted) != _key(self.quote):
            raise PermissionError(
                "These details differ from the last summary the user saw. Call "
                "propose_hold with the new details and ask the user to confirm them."
            )
        if self.quote_turn >= self.turn:
            raise PermissionError(
                "The user hasn't replied to this summary yet. Show it to them and "
                "wait for a yes before calling hold_booking."
            )
        hold = hold_booking(**arguments)
        self.quote = None  # one confirmation, one hold
        return hold
