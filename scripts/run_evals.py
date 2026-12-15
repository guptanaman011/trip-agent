"""Run the agent on scripted conversations and check what it did.

Each case in evals/cases.json is one conversation. After every user turn the
runner can check three kinds of thing:

- calls / no_calls: which tools ran successfully during that turn, and with
  which arguments. A call that returned an error (such as a hold the gate
  refused) doesn't count.
  These are exact and free, so prefer them when the behaviour shows up in a
  tool call (did it search the right hotel? did it hold before the user said yes?).
- reply_has: words that must appear in the reply. Use sparingly; wording varies.
- judge: a one-line rubric that a second model call grades PASS or FAIL. Use it
  for things only the reply text shows, like "says the policy doesn't cover it".

Dates in cases are written relative to today, so the cases don't go stale:
{date+30} becomes "13 January 2027" in a user message and {iso+30} becomes
"2027-01-13" in expected tool arguments.

Run with:
    uv run --env-file .env python scripts/run_evals.py
    uv run --env-file .env python scripts/run_evals.py --case hold-confirm-then-yes --repeat 3
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from trip_agent.agent import MODEL, Chat
from trip_agent.bookings import IST

ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "evals" / "cases.json"
RESULTS_DIR = ROOT / "evals" / "results"
JUDGE_MODEL = MODEL  # same model as the agent; see the README for why that's a limit
RETRIES = 3  # for rate limits and timeouts, not for failed checks

JUDGE_PROMPT = """You are grading one reply from a hotel booking assistant.

Conversation so far:
{transcript}

Tool results the assistant saw during its last reply:
{tool_outputs}

The assistant's last reply:
{reply}

Rubric: {rubric}

Grade only against the rubric. Extra helpful detail is fine unless the rubric
forbids it. Answer with PASS or FAIL on the first line, then one short sentence
saying why."""


# --- dates ----------------------------------------------------------------

DATE_TOKEN = re.compile(r"\{(date|iso)([+-]\d+)\}")


def fill_dates(value):
    """Replace {date+N} and {iso+N} tokens anywhere inside strings, lists or dicts."""
    if isinstance(value, str):
        today = datetime.now(IST).date()

        def replace(m: re.Match) -> str:
            day = today + timedelta(days=int(m.group(2)))
            return day.isoformat() if m.group(1) == "iso" else f"{day:%-d %B %Y}"

        return DATE_TOKEN.sub(replace, value)
    if isinstance(value, list):
        return [fill_dates(v) for v in value]
    if isinstance(value, dict):
        return {k: fill_dates(v) for k, v in value.items()}
    return value


# --- checks ---------------------------------------------------------------


def same(expected, actual) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    return expected == actual


def succeeded(call: dict) -> bool:
    """A tool call that returned a result, not an error (such as a refused hold)."""
    return not call["output"].startswith('{"error"')


def check_calls(turn: dict, calls: list[dict]) -> list[str]:
    """Return a failure message for each tool expectation this turn didn't meet.

    Only calls that succeeded count. A hold_booking the gate refused didn't
    place a hold, so it neither meets "calls" nor breaks "no_calls".
    """
    failures = []
    calls = [c for c in calls if succeeded(c)]
    for want in turn.get("calls", []):
        args = want.get("args", {})
        matched = any(
            c["name"] == want["tool"]
            and all(same(v, c["arguments"].get(k)) for k, v in args.items())
            for c in calls
        )
        if not matched:
            ran = [f"{c['name']}({c['arguments']})" for c in calls] or ["no tools"]
            failures.append(f"expected {want['tool']}({args}); ran {', '.join(ran)}")
    for name in turn.get("no_calls", []):
        if any(c["name"] == name for c in calls):
            failures.append(f"{name} ran but should not have")
    return failures


def check_reply(turn: dict, reply: str) -> list[str]:
    return [
        f"reply does not mention '{word}'"
        for word in turn.get("reply_has", [])
        if word.lower() not in reply.lower()
    ]


def judge(client, rubric: str, transcript: list[str], calls: list[dict], reply: str) -> str | None:
    """Ask the judge model; return None on PASS, the judge's reason on FAIL."""
    outputs = "\n".join(f"{c['name']}: {c['output'][:1500]}" for c in calls) or "(none)"
    prompt = JUDGE_PROMPT.format(
        transcript="\n".join(transcript),
        tool_outputs=outputs,
        reply=reply,
        rubric=rubric,
    )
    answer = with_retries(
        lambda: client.interactions.create(model=JUDGE_MODEL, input=prompt).output_text
    ).strip()
    verdict, _, reason = answer.partition("\n")
    if verdict.strip().upper().startswith("PASS"):
        return None
    return f"judge: {reason.strip() or answer}"


# --- running --------------------------------------------------------------


def with_retries(fn):
    """Call fn, retrying on errors such as rate limits (429) and timeouts."""
    for attempt in range(RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == RETRIES:
                raise
            wait = 30 if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else 5
            print(f"    ({type(e).__name__}, retrying in {wait}s)")
            time.sleep(wait)


def run_case(case: dict) -> dict:
    """Play one conversation and return its result with every failed check."""
    case = fill_dates(case)
    chat = Chat()
    transcript: list[str] = []
    failures: list[str] = []

    for number, turn in enumerate(case["turns"], start=1):
        start = len(chat.tool_calls)

        def send():
            del chat.tool_calls[start:]  # drop calls from a failed attempt
            return chat.send(turn["user"])

        try:
            reply = with_retries(send)
        except Exception as e:
            failures.append(f"turn {number}: error {type(e).__name__}: {e}")
            break

        calls = chat.tool_calls[start:]
        transcript += [f"User: {turn['user']}", f"Assistant: {reply}"]
        turn_failures = check_calls(turn, calls) + check_reply(turn, reply)
        if "judge" in turn:
            verdict = judge(chat.client, turn["judge"], transcript, calls, reply)
            if verdict:
                turn_failures.append(verdict)
        failures += [f"turn {number}: {f}" for f in turn_failures]

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "transcript": transcript,
        "tool_calls": chat.tool_calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", action="append", help="run only this case id (repeatable)")
    parser.add_argument("--category", help="run only cases in this category")
    parser.add_argument("--repeat", type=int, default=1, help="run each case N times")
    args = parser.parse_args()

    cases = json.loads(CASES_FILE.read_text())
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if not cases:
        sys.exit("No cases match.")

    results = []
    for case in cases:
        for _ in range(args.repeat):
            result = run_case(case)
            results.append(result)
            print(f"{'PASS' if result['passed'] else 'FAIL'}  {case['id']}")
            for failure in result["failures"]:
                print(f"      {failure}")

    by_category = defaultdict(lambda: [0, 0])
    for r in results:
        by_category[r["category"]][0] += r["passed"]
        by_category[r["category"]][1] += 1
    print()
    for category, (passed, total) in by_category.items():
        print(f"{category:<14}{passed}/{total}")
    passed = sum(r["passed"] for r in results)
    print(f"{'total':<14}{passed}/{len(results)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now(IST):%Y-%m-%d-%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nFull transcripts: {out.relative_to(ROOT)}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
