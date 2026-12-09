# Streaming Chatbot

A chat app built with Gradio's `ChatInterface`. Replies stream in token by token, and the full conversation history is sent with every message, so the model remembers earlier turns.

![Streaming chatbot demo](demo.gif)

## Features

- Token-by-token streaming using a Python generator
- Conversation memory handled through Gradio's message history
- Example prompts to start a conversation with one click
- Any OpenRouter model through the OpenAI-compatible client
- The assistant's personality is set by `SYSTEM_PROMPT` in `main.py`

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai) API key

## Setup

```bash
cd 02-gradio-chatbot
uv sync
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

## Usage

```bash
uv run main.py
```

Then open the local URL that Gradio prints.

## How it works

`respond(message, history)` builds the message list (system prompt, previous turns, new message), calls the model with `stream=True`, and yields the growing reply after each chunk. Gradio updates the chat bubble with every yielded value, which is what produces the streaming effect.
