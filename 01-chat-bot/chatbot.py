"""
chatbot.py

A simple command-line chatbot that talks to a model hosted on OpenRouter
(https://openrouter.ai) via the OpenAI-compatible Python client.

The script keeps a running conversation history in memory and sends the
full history with every request, so the model has context from earlier
turns. Type 'quit' to end the session.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Environment / configuration
# ---------------------------------------------------------------------------

# Load environment variables from a local .env file (if one exists).
# override=True means values from .env take precedence over any
# already-set environment variables with the same name.
load_dotenv(override=True)

# Read the OpenRouter API key from the environment.
# Make sure OPENROUTER_API_KEY is set in your .env file (or shell env)
# before running this script.
api_key = os.getenv('OPENROUTER_API_KEY')

# ---------------------------------------------------------------------------
# Client setup
# ---------------------------------------------------------------------------

# Create an OpenAI-compatible client pointed at OpenRouter's endpoint.
# OpenRouter exposes an OpenAI-style API that proxies requests to many
# different underlying model providers.
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

# The model identifier to use for this chatbot.
# Note: I'm not fully certain of the current availability, provider, or
# exact specs behind this specific model string. The ":free" suffix
# suggests a free-tier variant, but pricing/availability on OpenRouter
# can change — worth double-checking against OpenRouter's own model
# listing before relying on this in production.
MODEL = "nvidia/nemotron-3-super-120b-a12b:free"


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------

def main():
    """
    Run an interactive command-line chat loop.

    Maintains a list of messages (the conversation history) and appends
    each new user message and assistant reply to it, so the full
    conversation is resent to the model on every turn. The loop exits
    when the user types 'quit'.
    """
    messages = []  # Conversation history: list of {"role": ..., "content": ...} dicts
    print("Chatbot ready. Type 'quit' to exit.")

    while True:
        # Prompt the user for input.
        user_input = input("You: ")

        # Exit condition: user types 'quit' (case-insensitive).
        if user_input.lower() == "quit":
            break

        # Add the user's message to the conversation history.
        messages.append({"role": "user", "content": user_input})

        # Send the full conversation history to the model and get a response.
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=2048,
            messages=messages,
        )

        # Extract the assistant's reply text from the response object.
        reply = response.choices[0].message.content
        print(f"Assistant: {reply}")

        # Add the assistant's reply to the conversation history so it's
        # included as context in subsequent turns.
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    # Only run main() when this script is executed directly,
    # not when imported as a module elsewhere.
    main()
