# trip-agent

A hotel booking agent for trips in India. You ask in plain English and it searches 15 sample hotels in Goa, Jaipur and Manali, and answers questions about their rules from each hotel's policy document. When you want a room, it sums up the hold and places it only after you say yes.

It's written in Python with FastAPI, and uses Gemini tool calling.

## What it does

- Searches hotels by city, price and rating with a `search_hotels` tool.
- Answers questions about a hotel's rules, such as pets, children, check-in times, ID, payment and how to get there, from that hotel's policy document. It names the hotel and section the answer came from. When the documents don't cover a question, it says so instead of guessing.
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

### Agent loop

Each message goes to Gemini's Interactions API along with the four tool schemas. When the model asks for a tool, the code runs it and sends the result back. That repeats until the model answers in text, with a limit of 5 tool rounds per message.

When a tool fails, the error goes back to the model as JSON instead of crashing the request. The model then explains the problem to the user in plain words.

Gemini stores the conversation history. The app keeps only the id of the last finished turn and passes it with the next message. That id moves forward only when a turn completes, so a turn that fails halfway doesn't break the chat.

### Policy search (RAG)

Each hotel has a markdown policy file in `data/policies/`. The app splits every file into one chunk per section, 109 chunks in all, and embeds each chunk with `gemini-embedding-001` at 768 dimensions. The hotel name and section heading go into the embedded text along with the body. A line like "Pets are not allowed." says nothing about which hotel it belongs to.

A question gets embedded the same way. The chunks closest to it by cosine similarity go to the model, 4 by default. When the question is about one hotel, the agent passes its id and the search only looks at that hotel's chunks.

At 768 dimensions Gemini returns vectors of length about 0.59, not 1, so the code normalizes them before comparing. Embeddings are cached in `data/policy_index.json`, keyed by each chunk's text, so editing one section re-embeds only that section.

`scripts/check_retrieval.py` asks 16 questions whose right section is known in advance. All 16 come back first.

### Evals

`scripts/run_evals.py` plays 19 scripted conversations from `evals/cases.json` against the live model and checks each turn. The cases cover hotel search, policy answers, questions the policies don't answer, the hold flow and one prompt-injection attempt.

Most checks look at tool calls, because those are exact and cost nothing: did it search the right hotel's policies, and did `hold_booking` stay unused until the user said yes? What only shows up in the reply text, like "says the policy doesn't cover drones", goes to a second model call that grades the reply PASS or FAIL against a one-line rubric. Dates in the cases are relative to today (`{date+30}`), so they don't go stale.

The first run caught a real bug. Asked "I live in Jaipur. Can I stay at Station Road Budget Lodge?", the agent said yes in 5 out of 5 runs. It treated the question as a search and never read the policy, which turns away guests with a Jaipur address. One sentence in the prompt, saying that whether a guest can stay is a policy question, took it to 5 out of 5 correct.

After the fix, all 19 cases run 3 times each passed 56 of 57. The one failure was `hold-change-before-confirm`: the user changed the guest count from 1 to 2, and the agent placed the hold straight away instead of summing up again and asking. That's the confirm-before-hold rule slipping. It was only a prompt rule then, so it's now enforced in code (see Booking rules).

### Booking rules

Placing a hold takes two tools. `propose_hold` checks the details and returns the price without holding anything, and the model sums that up and asks the user. `hold_booking` then works only if the last proposal had the same hotel, dates, guest count and name (in any case) and the user has sent a message since. Otherwise it returns an error that says what's wrong, like "these details differ from the last summary", and the model proposes again. One proposal places one hold.

This lives in `HoldGate` in `bookings.py`, one per chat. It used to be a prompt rule, and the evals caught the model skipping it once in 57 runs. The prompt still asks for the confirm step, but now the code refuses a hold that skips it.

The detail checks run in code on every call too: unknown hotel, a check-in date in the past, a check-out not after check-in, a stay over 30 nights, zero guests and an empty name. `tests/test_hold_gate.py` covers the gate without calling the model.

## Run it

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and a Gemini API key. The free tier works.

```bash
echo "GEMINI_API_KEY=your-key" > .env
uv sync
```

The first policy question builds the embedding cache. The free tier allows 100 embedding requests a minute, so that takes about a minute and a half. After that, each question costs one embedding call.

To run the evals (roughly 80 model calls, a few minutes on the free tier):

```bash
uv run --env-file .env python scripts/run_evals.py
uv run --env-file .env python scripts/run_evals.py --case hold-confirm-then-yes --repeat 5
```

Each run saves full transcripts and tool calls to `evals/results/`.

To run the unit tests (no API key needed):

```bash
uv run pytest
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
| `src/trip_agent/policies.py` | Policy chunking, embeddings and `search_policies` |
| `src/trip_agent/bookings.py` | Booking checks, `hold_booking` and the `HoldGate` that enforces confirm-before-hold |
| `src/trip_agent/agent.py` | System prompt, tool schemas, the `Chat` class and the terminal chat |
| `src/trip_agent/main.py` | FastAPI app |
| `data/hotels.json` | The 15 sample hotels |
| `data/policies/` | One made-up policy document per hotel |
| `scripts/check_retrieval.py` | Retrieval check: 16 questions with a known right section |
| `evals/cases.json` | The 19 eval conversations and what to check after each turn |
| `scripts/run_evals.py` | Runs the evals and prints pass rates by category |
| `tests/test_hold_gate.py` | Unit tests for the `HoldGate` |

## Limits

- Holds and chat sessions live in memory. A restart clears them, and the API only works with a single server process. Redis or a database would fix both.
- The gate checks that the user replied after the summary, not what they said. If they answer "no" and the model calls `hold_booking` anyway with the same details, the gate lets it through. Telling yes from no would need another model call.
- Because Gemini stores the history, the app can't inspect or trim it, and moving to another provider means rewriting that part.
- The policy documents are made up, like the hotels. The 16 test questions were written alongside them, so 16 out of 16 shows the search works on this data. It doesn't show how it would do on real hotel documents with messier wording.
- The judge is the same model as the agent, so it can share the agent's blind spots. A stronger judge model would be more trustworthy.
- 19 cases is a small suite, and model output varies from run to run. A single pass or fail means little; `--repeat` shows how often a case passes.
- Every chunk is compared on every question. That's fine for 109 chunks. Thousands would need a vector database such as pgvector or Chroma.

## Next

- Deploy on AWS.
