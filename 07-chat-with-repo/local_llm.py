"""Chat with an open model from Hugging Face, running on this machine. No API key needed.

This is what the Hugging Face Space uses. There it runs on ZeroGPU: a GPU is attached only
while a function decorated with @spaces.GPU is running, and the time counts against the
visitor's free daily quota. The model is loaded once, when this module is imported,
because ZeroGPU expects models to be placed on the GPU at startup.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from threading import Thread

try:
    import spaces                      # must be imported before torch
    gpu = spaces.GPU(duration=45)      # seconds reserved per answer; only time used is charged
except ImportError:                    # not on a Space
    def gpu(fn):
        return fn

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
MAX_NEW_TOKENS = 700

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="auto")
model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


@gpu
def generate(messages: list[dict]) -> Iterator[str]:
    """Stream the answer in small pieces of text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors: list[Exception] = []

    def run():
        try:
            with torch.inference_mode():
                model.generate(**inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS,
                               do_sample=False, temperature=None, top_p=None, top_k=None)
        except Exception as e:
            errors.append(e)
            streamer.end()             # otherwise the loop below would wait forever

    thread = Thread(target=run)
    thread.start()
    for piece in streamer:
        if piece:
            yield piece
    thread.join()
    if errors:
        raise RuntimeError(f"{MODEL_ID} failed: {errors[0]}")


class LocalChat:
    """Passed around in place of the OpenAI client."""
    model = MODEL_ID

    def stream(self, messages: list[dict]) -> Iterator[str]:
        return generate(messages)
