"""Smoke test: can we reach Gemini with our free API key?

Run with:  uv run --env-file .env python scripts/hello_gemini.py
(.env holds GEMINI_API_KEY=... and is gitignored)
"""

import os

from google import genai

# timeout is in milliseconds: fail after 30s instead of hanging
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 30000})

interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="Say hi to a developer building a travel agent, in one line.",
)

print(interaction.output_text)
