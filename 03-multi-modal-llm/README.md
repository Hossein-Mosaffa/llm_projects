# FlightAI: Multimodal Airline Assistant

A customer-support chatbot for a fictional airline. It looks up ticket prices with **tool calling** against a SQLite database, reads every answer aloud with **text-to-speech**, and draws a **picture of the destination** when a city comes up.

![FlightAI demo](demo.gif)

## Features

- **Tool calling:** the model calls `get_ticket_price(destination_city)` when it needs a price. The app runs the query and returns the result, looping until the model has everything it needs, including several tool calls in one turn.
- **SQLite:** prices are stored in `prices.db`, created and filled with sample data on startup (London, Paris, Tokyo, Sydney).
- **Text-to-speech:** each reply is turned into audio that plays automatically.
- **Image generation:** a pop-art image of the destination city is generated whenever a price lookup happens.
- **Graceful degradation:** if the voice or image model fails, the chat still works and the error is printed to the console.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai) API key

## Setup

```bash
cd 03-multi-modal-llm
uv sync
echo "OPENROUTER_API_KEY=your_key_here" > .env
```

## Usage

```bash
uv run main.py
```

Open the local URL that Gradio prints and ask something like "How much is a ticket to Tokyo?"

## Models

Set at the top of `main.py`:

| Setting | Purpose |
|---|---|
| `CHAT_MODEL` | Chat model; must support tool calling |
| `TTS_MODEL` | Text-to-speech model |
| `IMAGE_MODEL` | Image model. Image generation costs a little OpenRouter credit; set it to `None` to turn it off |

Free models on OpenRouter change often. If one stops working, replace it with a current one.
