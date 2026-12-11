"""Hotel data and search logic, shared by the HTTP API and the agent."""

import json
from pathlib import Path

from pydantic import BaseModel

DATA_FILE = Path(__file__).parent.parent.parent / "data" / "hotels.json"


class Hotel(BaseModel):
    id: str
    name: str
    city: str
    area: str
    price_per_night: int
    rating: float
    distance_to_beach_km: float | None
    amenities: list[str]
    cancellation_policy: str


def load_hotels() -> list[Hotel]:
    with DATA_FILE.open() as f:
        return [Hotel(**h) for h in json.load(f)]


HOTELS = load_hotels()


def search_hotels(
    city: str | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
) -> list[Hotel]:
    """Return hotels matching the filters, best rated first."""
    results = HOTELS
    if city:
        results = [h for h in results if h.city.lower() == city.lower()]
    if max_price is not None:
        results = [h for h in results if h.price_per_night <= max_price]
    if min_rating is not None:
        results = [h for h in results if h.rating >= min_rating]
    return sorted(results, key=lambda h: h.rating, reverse=True)
