import base64
import json
import os
import sqlite3
from io import BytesIO

import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# ---------------------------------------------------------------------------
# Client setup
# ---------------------------------------------------------------------------
load_dotenv(override=True)

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit("OPENROUTER_API_KEY is not set (put it in a .env file).")

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

# Free models on OpenRouter.
CHAT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"        # free, supports tool calling
TTS_MODEL = "fish-audio/s3-pro:free"       # free text-to-speech

# OpenRouter has no free image models; each image costs a little credit.
# Set IMAGE_MODEL = None to turn image generation off.
IMAGE_MODEL = "black-forest-labs/flux.2-klein-4b"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------
DB = os.path.join(BASE_DIR, "prices.db")

with sqlite3.connect(DB) as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS prices (city TEXT PRIMARY KEY, price REAL)")


def set_ticket_price(city, price):
    with sqlite3.connect(DB) as conn:
        conn.execute(
            "INSERT INTO prices (city, price) VALUES (?, ?) "
            "ON CONFLICT(city) DO UPDATE SET price = ?",
            (city.lower(), price, price),
        )


def get_ticket_price(city):
    with sqlite3.connect(DB) as conn:
        row = conn.execute("SELECT price FROM prices WHERE city = ?", (city.lower(),)).fetchone()
    return f"Ticket price to {city} is ${row[0]}" if row else "No price data available for this city"


for city, price in {"london": 799, "paris": 899, "tokyo": 1420, "sydney": 2999}.items():
    set_ticket_price(city, price)

# ---------------------------------------------------------------------------
# Tool setup
# ---------------------------------------------------------------------------
price_function = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city. "
                   "Call this whenever you need to know a ticket price, for example "
                   "when a customer asks 'How much is a ticket to this city?'",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city that the customer wants to travel to",
            }
        },
        "required": ["destination_city"],
        "additionalProperties": False,
    },
}

tools = [{"type": "function", "function": price_function}]

# ---------------------------------------------------------------------------
# Image generation (OpenRouter: chat completions with image output)
# ---------------------------------------------------------------------------
def artist(city):
    if not IMAGE_MODEL:
        return None
    try:
        response = client.chat.completions.create(
            model=IMAGE_MODEL,
            messages=[{
                "role": "user",
                "content": f"An image representing a vacation in {city}, showing tourist spots "
                           f"and everything unique about {city}, in a vibrant pop-art style",
            }],
            extra_body={"modalities": ["image"]},
        )
        images = getattr(response.choices[0].message, "images", None) or []
        if not images:
            return None
        data_url = images[0]["image_url"]["url"]          # "data:image/png;base64,...."
        image_bytes = base64.b64decode(data_url.split(",", 1)[1])
        return Image.open(BytesIO(image_bytes))
    except Exception as e:
        print(f"[image] skipped: {e}")
        return None

# ---------------------------------------------------------------------------
# Text-to-speech
# ---------------------------------------------------------------------------
def talker(message):
    if not message:
        return None
    try:
        response = client.audio.speech.create(
            model=TTS_MODEL,
            voice="alloy",  # required by the SDK; providers may ignore it
            input=message,
            response_format="mp3",
            extra_body={"provider": {"only": ["fish-audio"]}},
        )
        path = os.path.join(BASE_DIR, "reply.mp3")
        with open(path, "wb") as f:
            f.write(response.content)
        return path
    except Exception as e:
        print(f"[voice] skipped: {e}")
        return None

# ---------------------------------------------------------------------------
# Chat function
# ---------------------------------------------------------------------------
system_message = """You are a helpful assistant for an airline called FlightAI.
Give short, courteous answers, no more than 1 sentence.
Always be accurate. If you don't know the answer, say so."""


def chat(history):
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    messages = [{"role": "system", "content": system_message}] + history

    response = client.chat.completions.create(model=CHAT_MODEL, messages=messages, tools=tools)
    cities = []

    while response.choices[0].finish_reason == "tool_calls":
        assistant_message = response.choices[0].message
        messages.append(assistant_message)
        for tool_call in assistant_message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            city = args["destination_city"]
            cities.append(city)
            messages.append({
                "role": "tool",
                "content": get_ticket_price(city),
                "tool_call_id": tool_call.id,
            })
        response = client.chat.completions.create(model=CHAT_MODEL, messages=messages, tools=tools)

    reply = response.choices[0].message.content or ""
    history.append({"role": "assistant", "content": reply})

    image = artist(cities[0]) if cities else None   # draw only when a destination came up
    voice = talker(reply)

    return history, voice, image

# ---------------------------------------------------------------------------
# UI setup
# ---------------------------------------------------------------------------
with gr.Blocks() as ui:
    with gr.Row():
        chatbot = gr.Chatbot(height=500)
        image_output = gr.Image(height=500)
    with gr.Row():
        audio_output = gr.Audio(autoplay=True)
    with gr.Row():
        entry = gr.Textbox(label="Chat with our AI Assistant:")

    def put_message_in_chatbot(message, history):
        return "", history + [{"role": "user", "content": message}]

    entry.submit(
        put_message_in_chatbot,
        inputs=[entry, chatbot],
        outputs=[entry, chatbot],
    ).then(
        chat,
        inputs=chatbot,
        outputs=[chatbot, audio_output, image_output],
    )

if __name__ == "__main__":
    ui.launch()
