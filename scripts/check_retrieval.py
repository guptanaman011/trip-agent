"""Check that search_policies finds the right section for known questions.

Retrieval is the part of RAG you can test without the chat model: for each
question we know which hotel and section hold the answer. A hit at 1 means it
came back first; a hit at 4 means it was somewhere in the 4 chunks the agent sees.

Run with:  uv run --env-file .env python scripts/check_retrieval.py
"""

from trip_agent.policies import search_policies

# (question, hotel_id filter or None, expected hotel_id, expected section)
CASES = [
    # Filtered to one hotel: does the right section win?
    ("Can I bring my dog?", "jai-002", "jai-002", "Pets"),
    ("What time is check-in?", "goa-003", "goa-003", "Check-in and check-out"),
    ("Is breakfast included and when is it served?", "jai-001", "jai-001", "Food and facilities"),
    ("Do you take credit cards?", "goa-005", "goa-005", "ID and payment"),
    ("Can my 5 year old stay with us?", "goa-004", "goa-004", "Guests, children and extra beds"),
    ("How do I get from the airport?", "goa-003", "goa-003", "Airport shuttle"),
    ("Is the price per bed or per room?", "jai-005", "jai-005", "Rooms and pricing"),
    ("Can I drive my car up to the cottage in January?", "man-001", "man-001", "Winter and access"),
    ("What happens if snow closes the road?", "man-002", "man-002", "Cancellation"),
    ("Will I get a refund if I cancel 3 days before?", "man-003", "man-003", "Cancellation"),
    ("Is there a lift?", "jai-001", "jai-001", "Food and facilities"),
    ("Is it noisy at night?", "goa-006", "goa-006", "Food and facilities"),
    # No filter: the hotel name is in the question, so the right hotel must win too.
    ("Are pets allowed at Pine Ridge Cottages?", None, "man-001", "Pets"),
    ("Does Station Road Budget Lodge accept guests from Jaipur?", None, "jai-003", "ID and payment"),
    ("When is Riverside Camp Kullu open?", None, "man-004", "Check-in and check-out"),
    ("Does Coral Bay Resort have a gym?", None, "goa-003", "Food and facilities"),
]


def main() -> None:
    hits_at_1 = hits_at_4 = 0
    for question, hotel_id, want_hotel, want_section in CASES:
        results = search_policies(question, hotel_id=hotel_id, top_k=4)
        found = [(r.hotel_id, r.section) for r in results]
        rank = found.index((want_hotel, want_section)) + 1 if (want_hotel, want_section) in found else None
        hits_at_1 += rank == 1
        hits_at_4 += rank is not None
        mark = "ok  " if rank == 1 else (f"#{rank}  " if rank else "MISS")
        top = results[0]
        print(f"{mark} {question[:52]:<52} top: {top.hotel_id} {top.section} ({top.score})")
    n = len(CASES)
    print(f"\nhit@1: {hits_at_1}/{n}   hit@4: {hits_at_4}/{n}")


if __name__ == "__main__":
    main()
