def main() -> None:
    """Entry point for the `trip-agent` command: opens an interactive chat."""
    from trip_agent.agent import chat_loop  # imported here to keep `import trip_agent` light

    chat_loop()
