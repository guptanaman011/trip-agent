from fastapi import FastAPI, Query

from trip_agent.hotels import Hotel, search_hotels

app = FastAPI(title="Trip Agent")


@app.get("/hotels")
def get_hotels(
    city: str | None = None,
    max_price: int | None = Query(default=None, gt=0),
    min_rating: float | None = Query(default=None, ge=0, le=5),
) -> list[Hotel]:
    return search_hotels(city=city, max_price=max_price, min_rating=min_rating)
