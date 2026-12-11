"""A travel agent that searches hotels and places holds, using Gemini tool calls.

Run with:
    uv run --env-file .env python -m trip_agent.agent "hotels in Goa under 5000"
"""

import json
import os
import sys
from datetime import datetime

from google import genai
from pydantic import BaseModel

from trip_agent.bookings import HOLD_MINUTES, IST, hold_booking
from trip_agent.hotels import search_hotels

MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 5  # stop if the model keeps calling tools without answering

SYSTEM_PROMPT = (
    "You are a hotel booking assistant for trips in India. "
    "Use the search_hotels tool to find hotels; never invent hotels, prices or policies. "
    "Our data covers only Goa, Jaipur and Manali. If the user asks about another city, "
    "or nothing matches, say so plainly. Mention tradeoffs such as rating, distance to "
    "the beach, dorm beds or strict cancellation when they matter to the request. "
    "Prices are per night in Indian rupees.\n\n"
    "Holds: call hold_booking only when the user has clearly asked to hold or book a "
    "specific hotel AND has given check-in and check-out dates, the number of guests "
    "and the guest's name. If any of these is missing, ask for it; never guess a date "
    "or a name. Get the hotel id from search_hotels results. "
    f"A hold is not a confirmed booking and takes no payment; it expires after "
    f"{HOLD_MINUTES} minutes. After placing one, give the hold id, the dates, the total "
    "price and the cancellation policy. If hold_booking returns an error, explain it "
    "to the user in plain words."
)

SEARCH_TOOL = {
    "type": "function",
    "name": "search_hotels",
    "description": (
        "Search the hotel inventory. Returns matching hotels, best rated first, with "
        "price per night (INR), rating, area, distance to the beach in km (null if the "
        "city has no beach), amenities and cancellation policy. Call it whenever the "
        "user asks about hotels, prices, ratings, amenities or cancellation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name, e.g. 'Goa'. Omit to search every city.",
            },
            "max_price": {
                "type": "integer",
                "description": "Highest acceptable price per night in INR.",
            },
            "min_rating": {
                "type": "number",
                "description": "Lowest acceptable rating, from 0 to 5.",
            },
        },
        "required": [],
    },
}

HOLD_TOOL = {
    "type": "function",
    "name": "hold_booking",
    "description": (
        f"Hold a room at one hotel for {HOLD_MINUTES} minutes so the guest can decide. "
        "Not a confirmed booking; no payment is taken. Returns the hold id, number of "
        "nights, total price in INR, cancellation policy and expiry time, or an error."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hotel_id": {
                "type": "string",
                "description": "The hotel's id from search_hotels, e.g. 'goa-001'.",
            },
            "check_in": {
                "type": "string",
                "description": "Check-in date as YYYY-MM-DD.",
            },
            "check_out": {
                "type": "string",
                "description": "Check-out date as YYYY-MM-DD, after check_in.",
            },
            "guests": {
                "type": "integer",
                "description": "Number of guests, at least 1.",
            },
            "guest_name": {
                "type": "string",
                "description": "Full name the hold is under.",
            },
        },
        "required": ["hotel_id", "check_in", "check_out", "guests", "guest_name"],
    },
}

# Tools the model may call, by name. Adding a tool means adding it to both.
TOOLS = {"search_hotels": search_hotels, "hold_booking": hold_booking}
TOOL_SCHEMAS = [SEARCH_TOOL, HOLD_TOOL]


def to_json(result) -> str:
    """Turn a tool's return value (a model or a list of models) into JSON text."""
    if isinstance(result, list):
        return json.dumps([item.model_dump(mode="json") for item in result])
    if isinstance(result, BaseModel):
        return json.dumps(result.model_dump(mode="json"))
    return json.dumps(result)


def run_tool(name: str, arguments: dict) -> str:
    """Run one tool call and return its result as JSON text. Never raises."""
    tool = TOOLS.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = tool(**arguments)
    except Exception as e:  # bad arguments from the model, bugs, etc.
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return to_json(result)


def system_prompt() -> str:
    # The model doesn't know today's date; it needs it to read "next Friday".
    today = datetime.now(IST)
    return f"{SYSTEM_PROMPT}\n\nToday is {today:%A, %d %B %Y}, India time."


def run_agent(question: str, verbose: bool = False) -> str:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"timeout": 60_000},  # milliseconds
    )

    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=system_prompt(),
        input=question,
        tools=TOOL_SCHEMAS,
    )

    for _ in range(MAX_TURNS):
        calls = [s for s in interaction.steps if s.type == "function_call"]
        if not calls:
            return interaction.output_text

        results = []
        for call in calls:
            output = run_tool(call.name, call.arguments)
            if verbose:
                print(f"  [tool] {call.name}({call.arguments}) -> {output[:120]}...")
            results.append(
                {
                    "type": "function_result",
                    "name": call.name,
                    "call_id": call.id,
                    "result": [{"type": "text", "text": output}],
                }
            )

        # Send every result back in one request, linked to the previous turn.
        interaction = client.interactions.create(
            model=MODEL,
            system_instruction=system_prompt(),
            previous_interaction_id=interaction.id,
            input=results,
            tools=TOOL_SCHEMAS,
        )

    raise RuntimeError(f"No final answer after {MAX_TURNS} tool rounds")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m trip_agent.agent "your question"')
    print(run_agent(sys.argv[1], verbose=True))
