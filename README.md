# trip-agent

A hotel booking agent for trips in India. You ask in plain English and it searches 15 sample hotels in Goa, Jaipur and Manali. When you want a room, it sums up the hold and places it only after you say yes.

It's written in Python with FastAPI, and uses Gemini tool calling.

## What it does

- Searches hotels by city, price and rating with a `search_hotels` tool.
- Places a 15-minute hold with a `hold_booking` tool. A hold takes no payment.
- Remembers the conversation, so follow-ups like "hold the cheapest one" and "yes" work.
- Checks with you before acting. It lists the hotel, dates, guests, name and total, then waits for a yes.
- Serves the same agent over HTTP at `POST /chat`, with one conversation per session id.

## Example

```
you> hotels in Manali under 3000
agent> Riverside Camp Kullu, 4.0, ₹1,600 a night, non-refundable
       Mall Road Comfort Inn, 3.6, ₹2,700 a night, 50% refund up to 48 hours before
you> hold the best rated one for Ravi Kumar, 1 guest, 5 to 7 Feb 2027
agent> Riverside Camp Kullu, 2 nights, ₹3,200, non-refundable.
       Shall I go ahead and place this hold for you?
you> yes
agent> Held. Hold ID hold_1aeaf813, expires in 15 minutes. No payment taken.
```

These replies are shortened. The real ones are longer and use markdown.

## How it works

Each message goes to Gemini's Interactions API along with the two tool schemas. When the model asks for a tool, the code runs it and sends the result back. That repeats until the model answers in text, with a limit of 5 tool rounds per message.

When a tool fails, the error goes back to the model as JSON instead of crashing the request. The model then explains the problem to the user in plain words.

Gemini stores the conversation history. The app keeps only the id of the last finished turn and passes it with the next message. That id moves forward only when a turn completes, so a turn that fails halfway doesn't break the chat.

The booking rules are written twice. The prompt tells the model to ask for missing details and to confirm first. Separately, `hold_booking` checks in code for an unknown hotel, a check-in date in the past, a check-out not after check-in, a stay over 30 nights, zero guests and an empty name. The model follows the prompt most of the time. The code checks run every time.

## Run it

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and a Gemini API key. The free tier works.

```bash
echo "GEMINI_API_KEY=your-key" > .env
uv sync
```

To chat in the terminal:

```bash
uv run --env-file .env trip-agent
```

To run the API on port 8000:

```bash
uv run --env-file .env uvicorn trip_agent.main:app --reload
```

Start a conversation, then send the returned `session_id` to continue it:

```bash
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "hotels in Goa near the beach"}'

curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id": "<id from the first reply>", "message": "hold the first one for Asha Rao, 2 guests, 10 to 13 Jan 2027"}'
```

## API

| Endpoint | Input | Returns |
|---|---|---|
| `GET /hotels` | Query parameters `city`, `max_price`, `min_rating`, all optional | Matching hotels, best rated first |
| `POST /chat` | JSON body `{"message": "...", "session_id": "..."}`. Leave out `session_id` to start a new conversation | `{"session_id": "...", "reply": "..."}` |

`POST /chat` returns 404 for an unknown `session_id` and 502 when the model call fails. FastAPI serves interactive docs at `/docs`.

## Code layout

| File | What's in it |
|---|---|
| `src/trip_agent/hotels.py` | Hotel model and search |
| `src/trip_agent/bookings.py` | `hold_booking` and its checks |
| `src/trip_agent/agent.py` | System prompt, tool schemas, the `Chat` class and the terminal chat |
| `src/trip_agent/main.py` | FastAPI app |
| `data/hotels.json` | The 15 sample hotels |

## Limits

- Holds and chat sessions live in memory. A restart clears them, and the API only works with a single server process. Redis or a database would fix both.
- The confirm-before-hold step is a prompt rule. Nothing in the code stops the model from calling `hold_booking` early.
- Because Gemini stores the history, the app can't inspect or trim it, and moving to another provider means rewriting that part.
- The data doesn't say whether a dorm's price is per bed or per room, so a dorm total for 2 guests may be half what it should be.

## Next

- Answer questions about hotel policies and FAQs with retrieval (RAG).
- An eval suite that scores the agent on a fixed set of conversations.
- Deploy on AWS.
