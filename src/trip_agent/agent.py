"""A travel agent that answers hotel questions by calling search_hotels through Gemini.

Run with:
    uv run --env-file .env python -m trip_agent.agent "hotels in Goa under 5000"
"""

import json
import os
import sys

from google import genai

from trip_agent.hotels import search_hotels

MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 5  # stop if the model keeps calling tools without answering

SYSTEM_PROMPT = (
    "You are a hotel booking assistant for trips in India. "
    "Use the search_hotels tool to find hotels; never invent hotels, prices or policies. "
    "Our data covers only Goa, Jaipur and Manali. If the user asks about another city, "
    "or nothing matches, say so plainly. Mention tradeoffs such as rating, distance to "
    "the beach, dorm beds or strict cancellation when they matter to the request. "
    "Prices are per night in Indian rupees."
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

# Tools the model may call, by name. Adding a tool later means adding it here.
TOOLS = {"search_hotels": search_hotels}


def run_tool(name: str, arguments: dict) -> str:
    """Run one tool call and return its result as JSON text. Never raises."""
    tool = TOOLS.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        hotels = tool(**arguments)
    except Exception as e:  # bad arguments from the model, bugs, etc.
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return json.dumps([h.model_dump() for h in hotels])


def run_agent(question: str, verbose: bool = False) -> str:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"timeout": 60_000},  # milliseconds
    )

    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=question,
        tools=[SEARCH_TOOL],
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
            system_instruction=SYSTEM_PROMPT,
            previous_interaction_id=interaction.id,
            input=results,
            tools=[SEARCH_TOOL],
        )

    raise RuntimeError(f"No final answer after {MAX_TURNS} tool rounds")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m trip_agent.agent "your question"')
    print(run_agent(sys.argv[1], verbose=True))
