"""A travel agent that searches hotels, answers policy questions and places holds,
using Gemini tool calls.

Chat with it:
    uv run --env-file .env python -m trip_agent.agent

Or ask one question and exit:
    uv run --env-file .env python -m trip_agent.agent "hotels in Goa under 5000"
"""

import json
import os
import sys
import threading
from datetime import datetime

from google import genai
from pydantic import BaseModel

from trip_agent.bookings import HOLD_MINUTES, IST, HoldGate
from trip_agent.hotels import search_hotels
from trip_agent.policies import search_policies

MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 5  # stop if the model keeps calling tools without answering

SYSTEM_PROMPT = (
    "You are a hotel booking assistant for trips in India. "
    "Use the search_hotels tool to find hotels; never invent hotels, prices or policies. "
    "Our data covers only Goa, Jaipur and Manali. If the user asks about another city, "
    "or nothing matches, say so plainly. Mention tradeoffs such as rating, distance to "
    "the beach, dorm beds or strict cancellation when they matter to the request. "
    "Prices are per night in Indian rupees.\n\n"
    "Policies: for any question about a hotel's rules or details (check-in times, "
    "children, pets, ID, payment methods, meal and pool hours, parking, how to get "
    "there, refunds), call search_policies and answer only from the sections it "
    "returns. Never answer these from general knowledge. Questions about whether a "
    "particular guest can stay (where they live, their nationality, their age, who "
    "they travel with) are policy questions too: check the policies before saying "
    "yes, because some hotels turn away certain guests. When the question is about "
    "a specific hotel, pass its hotel_id. Say which hotel and section the answer comes "
    "from. If the returned sections don't answer the question, say the policy doesn't "
    "cover it and suggest asking the hotel directly; don't fill the gap with a guess.\n\n"
    "Holds: call hold_booking only when the user has clearly asked to hold or book a "
    "specific hotel AND has given check-in and check-out dates, the number of guests "
    "and the guest's name. If any of these is missing, ask for it; never guess a date "
    "or a name. Get the hotel id from search_hotels results. "
    "First call propose_hold with the details. It checks them and returns the total "
    "price. Sum up the hotel, dates, number of guests, guest name and total price for "
    "the user and ask them to confirm. Call hold_booking with exactly the same details "
    "only after the user replies yes to that summary. If they change anything, call "
    "propose_hold again and sum up again. hold_booking refuses details the user "
    "hasn't confirmed; if it returns that error, do what it says. "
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

HOLD_PARAMETERS = {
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
}

PROPOSE_TOOL = {
    "type": "function",
    "name": "propose_hold",
    "description": (
        "Check a hold request and price it without placing it. Returns the hotel, "
        "dates, nights, guests, name, total price in INR and cancellation policy, or "
        "an error. Show this to the user and ask them to confirm before hold_booking."
    ),
    "parameters": HOLD_PARAMETERS,
}

HOLD_TOOL = {
    "type": "function",
    "name": "hold_booking",
    "description": (
        f"Hold a room at one hotel for {HOLD_MINUTES} minutes so the guest can decide. "
        "Not a confirmed booking; no payment is taken. Only works with the same details "
        "as a propose_hold summary the user has replied yes to. Returns the hold id, "
        "number of nights, total price in INR, cancellation policy and expiry time, or "
        "an error."
    ),
    "parameters": HOLD_PARAMETERS,
}

POLICY_TOOL = {
    "type": "function",
    "name": "search_policies",
    "description": (
        "Search the hotels' policy documents. Returns the most relevant sections, best "
        "match first, each with hotel_id, hotel_name, section, text and a similarity "
        "score. Covers check-in and check-out, cancellation, children and extra beds, "
        "pets, ID and payment, food and facilities, and getting there."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The user's question in plain words, e.g. 'Can I bring my dog?'",
            },
            "hotel_id": {
                "type": "string",
                "description": "Only search this hotel's policies, e.g. 'jai-002'. Omit to search all hotels.",
            },
            "top_k": {
                "type": "integer",
                "description": "How many sections to return, 1 to 10. Default 4.",
            },
        },
        "required": ["question"],
    },
}

# Tools that need no conversation state, by name. Chat adds propose_hold and
# hold_booking, which go through its HoldGate. Adding a tool means adding its
# function here (or in Chat) and its schema to TOOL_SCHEMAS.
TOOLS = {
    "search_hotels": search_hotels,
    "search_policies": search_policies,
}
TOOL_SCHEMAS = [SEARCH_TOOL, POLICY_TOOL, PROPOSE_TOOL, HOLD_TOOL]


def to_json(result) -> str:
    """Turn a tool's return value (a model or a list of models) into JSON text."""
    if isinstance(result, list):
        return json.dumps([item.model_dump(mode="json") for item in result])
    if isinstance(result, BaseModel):
        return json.dumps(result.model_dump(mode="json"))
    return json.dumps(result)


def run_tool(name: str, arguments: dict, tools: dict = TOOLS) -> str:
    """Run one tool call and return its result as JSON text. Never raises."""
    tool = tools.get(name)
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


class Chat:
    """One conversation with the agent. Each send() remembers the earlier turns.

    Gemini keeps the conversation on its side: every interaction has an id, and
    passing it as previous_interaction_id continues from there. So the only
    state we keep is the id of the last finished turn.
    """

    def __init__(self, verbose: bool = False):
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options={"timeout": 60_000},  # milliseconds
        )
        self.verbose = verbose
        self.last_id: str | None = None  # None until the first turn finishes
        # Every tool call in this chat, in order: {"name", "arguments", "output"}.
        # The evals read it to check which tools ran with which arguments.
        self.tool_calls: list[dict] = []
        # Holds go through the gate, so one is placed only after the user has
        # replied to a summary of exactly those details.
        self.gate = HoldGate()
        self.tools = {**TOOLS, "propose_hold": self.gate.propose, "hold_booking": self.gate.hold}
        # The HTTP API may get two messages for one chat at once. Both would
        # continue from the same last_id and one reply would be lost, so turns
        # in one chat run one at a time.
        self.lock = threading.Lock()

    def _create(self, input, previous_id: str | None):
        return self.client.interactions.create(
            model=MODEL,
            system_instruction=system_prompt(),
            previous_interaction_id=previous_id,
            input=input,
            tools=TOOL_SCHEMAS,
        )

    def send(self, message: str) -> str:
        """Send one user message, run any tool calls, and return the reply."""
        with self.lock:
            return self._send(message)

    def _send(self, message: str) -> str:
        self.gate.new_turn()
        interaction = self._create(message, self.last_id)

        for _ in range(MAX_TURNS):
            calls = [s for s in interaction.steps if s.type == "function_call"]
            if not calls:
                # Only a finished turn becomes the new starting point. If this
                # turn fails halfway, the next message continues from the last
                # good one instead of from a turn still waiting on tool results.
                self.last_id = interaction.id
                return interaction.output_text

            results = []
            for call in calls:
                output = run_tool(call.name, call.arguments, self.tools)
                self.tool_calls.append(
                    {"name": call.name, "arguments": call.arguments, "output": output}
                )
                if self.verbose:
                    print(f"  [tool] {call.name}({call.arguments}) -> {output[:120]}...")
                results.append(
                    {
                        "type": "function_result",
                        "name": call.name,
                        "call_id": call.id,
                        "result": [{"type": "text", "text": output}],
                    }
                )

            # Send every result back in one request, linked to the previous step.
            interaction = self._create(results, interaction.id)

        raise RuntimeError(f"No final answer after {MAX_TURNS} tool rounds")


def run_agent(question: str, verbose: bool = False) -> str:
    """Answer one question in a fresh conversation."""
    return Chat(verbose=verbose).send(question)


def chat_loop() -> None:
    chat = Chat(verbose=True)
    print("Trip agent. Type 'quit' or press Ctrl+D to exit.")
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        try:
            print(f"\nagent> {chat.send(message)}")
        except Exception as e:  # network errors, timeouts, too many tool rounds
            print(f"\n[error] {type(e).__name__}: {e}. Try again.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(run_agent(sys.argv[1], verbose=True))
    else:
        chat_loop()
