import uuid

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from trip_agent.agent import Chat
from trip_agent.hotels import Hotel, search_hotels

app = FastAPI(title="Trip Agent")


@app.get("/hotels")
def get_hotels(
    city: str | None = None,
    max_price: int | None = Query(default=None, gt=0),
    min_rating: float | None = Query(default=None, ge=0, le=5),
) -> list[Hotel]:
    return search_hotels(city=city, max_price=max_price, min_rating=min_rating)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        description="Omit to start a new conversation; send the returned id to continue it.",
    )


class ChatResponse(BaseModel):
    session_id: str
    reply: str


# session_id -> Chat. In memory, so a restart ends every conversation, and it
# only works with one server process. A real deployment would keep this in Redis
# or a database.
SESSIONS: dict[str, Chat] = {}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    # A plain def (not async) on purpose: Chat.send blocks on the network, and
    # FastAPI runs plain defs in a thread pool so other requests aren't stuck.
    if request.session_id is None:
        session_id = uuid.uuid4().hex
        SESSIONS[session_id] = Chat()
    else:
        session_id = request.session_id
        if session_id not in SESSIONS:
            raise HTTPException(
                status_code=404,
                detail="Unknown session_id. Omit it to start a new conversation.",
            )

    try:
        reply = SESSIONS[session_id].send(request.message)
    except Exception as e:  # Gemini down, timeout, too many tool rounds
        raise HTTPException(status_code=502, detail=f"The agent failed: {e}") from e
    return ChatResponse(session_id=session_id, reply=reply)
