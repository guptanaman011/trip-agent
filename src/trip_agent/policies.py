"""Search hotel policy documents (RAG retrieval).

Each hotel has a markdown file in data/policies/. We split each file into one
chunk per "## " section, turn every chunk into an embedding (a list of numbers
that captures its meaning), and answer a question by embedding it the same way
and returning the chunks whose embeddings point in the most similar direction.

Embeddings are cached in data/policy_index.json, keyed by each chunk's text, so
only new or edited sections are sent to Gemini again.
"""

import hashlib
import json
import math
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from trip_agent.hotels import HOTELS

DATA_DIR = Path(__file__).parent.parent.parent / "data"
POLICY_DIR = DATA_DIR / "policies"
INDEX_FILE = DATA_DIR / "policy_index.json"

EMBED_MODEL = "gemini-embedding-001"
DIMENSIONS = 768  # the model can return up to 3072; 768 is plenty for 15 short documents
# The free tier allows 100 embedding requests a minute, and every text in a
# batch counts as one request. Small batches plus a wait on 429 stay under it.
BATCH_SIZE = 40
MAX_RETRIES = 3
DEFAULT_TOP_K = 4


class PolicyChunk(BaseModel):
    hotel_id: str
    hotel_name: str
    section: str
    text: str


class PolicyMatch(PolicyChunk):
    score: float  # cosine similarity, higher is closer


def load_chunks() -> list[PolicyChunk]:
    """Split every policy file into one chunk per '## ' section."""
    names = {h.id: h.name for h in HOTELS}
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        hotel_id = path.stem
        if hotel_id not in names:
            raise ValueError(f"{path.name} doesn't match any hotel id in hotels.json")
        for block in path.read_text().split("\n## ")[1:]:  # [0] is the '# title' line
            section, _, body = block.partition("\n")
            chunks.append(
                PolicyChunk(
                    hotel_id=hotel_id,
                    hotel_name=names[hotel_id],
                    section=section.strip(),
                    text=body.strip(),
                )
            )
    return chunks


def embedding_text(chunk: PolicyChunk) -> str:
    # The section body alone ("Pets are not allowed.") says nothing about which
    # hotel it belongs to, so the hotel name and heading go into the embedding too.
    return f"{chunk.hotel_name}. {chunk.section}. {chunk.text}"


def _client() -> genai.Client:
    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"timeout": 60_000},  # milliseconds
    )


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed texts with Gemini. task_type is RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY.

    The two task types are tuned to work together: documents are embedded for
    being found, questions for finding them.
    """
    client = _client()
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=DIMENSIONS
                    ),
                )
                break
            except errors.ClientError as e:
                if e.code != 429 or attempt == MAX_RETRIES:
                    raise
                print(f"  [embed] rate limited, waiting 60s ({attempt + 1}/{MAX_RETRIES})")
                time.sleep(60)  # the limit is per minute
        vectors.extend(normalize(e.values) for e in response.embeddings)
    return vectors


def normalize(vector: list[float]) -> list[float]:
    # Scale to length 1, so cosine similarity becomes a plain dot product.
    # Gemini only returns normalized vectors at the full 3072 dimensions.
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector]


def _key(text: str) -> str:
    return hashlib.sha256(f"{EMBED_MODEL}:{DIMENSIONS}:{text}".encode()).hexdigest()[:16]


def build_index() -> list[tuple[PolicyChunk, list[float]]]:
    """Return every chunk with its embedding, embedding only what isn't cached."""
    chunks = load_chunks()
    texts = [embedding_text(c) for c in chunks]
    cache: dict[str, list[float]] = (
        json.loads(INDEX_FILE.read_text()) if INDEX_FILE.exists() else {}
    )

    missing = [t for t in texts if _key(t) not in cache]
    # One batch at a time, saving after each, so a failure halfway keeps what's done.
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        for text, vector in zip(batch, embed(batch, "RETRIEVAL_DOCUMENT")):
            cache[_key(text)] = vector
        INDEX_FILE.write_text(json.dumps(cache))

    # Drop entries for sections that were edited or deleted.
    current = {_key(t) for t in texts}
    if set(cache) - current:
        cache = {k: v for k, v in cache.items() if k in current}
        INDEX_FILE.write_text(json.dumps(cache))

    return [(c, cache[_key(t)]) for c, t in zip(chunks, texts)]


_INDEX: list[tuple[PolicyChunk, list[float]]] | None = None


def get_index() -> list[tuple[PolicyChunk, list[float]]]:
    """Build the index on first use, then reuse it for the life of the process."""
    global _INDEX
    if _INDEX is None:
        _INDEX = build_index()
    return _INDEX


def search_policies(
    question: str,
    hotel_id: str | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> list[PolicyMatch]:
    """Return the policy sections most relevant to the question, best first.

    Pass hotel_id to search only that hotel's policies. Without it, a question
    like "are pets allowed?" can match any hotel's pet section.
    """
    index = get_index()
    if hotel_id is not None:
        if not any(chunk.hotel_id == hotel_id for chunk, _ in index):
            raise ValueError(f"No policies for hotel id '{hotel_id}'. Use an id from search_hotels.")
        index = [(c, v) for c, v in index if c.hotel_id == hotel_id]

    [query] = embed([question], "RETRIEVAL_QUERY")
    scored = [
        PolicyMatch(**chunk.model_dump(), score=round(sum(a * b for a, b in zip(query, vector)), 4))
        for chunk, vector in index
    ]
    scored.sort(key=lambda m: m.score, reverse=True)
    return scored[: max(1, min(top_k, 10))]
