"""Smoke test: can we reach Claude through the Anthropic API?"""

import anthropic

# No key in code: the client finds the credentials from `ant auth login`
# (or ANTHROPIC_API_KEY if that is set).
client = anthropic.Anthropic()

message = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Say hi to a developer building a travel agent, in one line."}],
)

for block in message.content:
    if block.type == "text":
        print(block.text)

print(f"\n[stop_reason={message.stop_reason}, input_tokens={message.usage.input_tokens}, output_tokens={message.usage.output_tokens}]")


-  Building an in-house hotel booking platform processing 200+ bookings monthly
- Reducing API costs by approximately 40% through Redis caching
- Leading a database migration involving 1M+ documents