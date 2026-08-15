import os

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Setup: load API key and create the OpenAI-compatible client
# ---------------------------------------------------------------------------

load_dotenv(override=True)

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit(
        "Error: OPENROUTER_API_KEY was not found. Add it to your .env file."
    )

MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
BASE_URL = "https://openrouter.ai/api/v1"

client = OpenAI(base_url=BASE_URL, api_key=api_key)

SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable assistant. Answer clearly and "
    "concisely. If you don't know something, say so instead of guessing."
)



# ---------------------------------------------------------------------------
# Core chat function (must be a generator to enable streaming)
# ---------------------------------------------------------------------------

def respond(message: str, history: list[dict[str, str]]):
    """Stream a response for the latest user message.

    Args:
        message: The newest message the user just typed.
        history: Prior turns, auto-managed by gr.ChatInterface when
            type="messages" -- a list of {"role": ..., "content": ...} dicts.

    Yields:
        The progressively growing assistant response (Gradio replaces the
        chat bubble's content with each yielded value).
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
    )

    partial_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        partial_response += delta
        yield partial_response


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

demo = gr.ChatInterface(
    fn=respond,
    title="🤖 Streaming Chatbot",
    description=(
        f"Powered by `{MODEL}` via OpenRouter. Responses stream in "
        "token-by-token."
    ),
    examples=[
        "Explain what a transformer model is, in simple terms.",
        "Give me a 3-step plan to learn PyTorch this month.",
        "Write a haiku about Linux servers.",
    ],
)

if __name__ == "__main__":
    demo.launch(theme="soft")


