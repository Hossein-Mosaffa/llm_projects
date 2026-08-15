import os
 
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
 
from content_extractor import extract_content

load_dotenv(override=True)
 
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise SystemExit(
        "Error: API_KEY was not found. Add it to your .env file."
    )

MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
base_url="https://openrouter.ai/api/v1"
client = OpenAI(base_url=base_url, api_key=api_key)

SYSTEM_PROMPT = """
You are a precise, neutral summarization assistant. Your job is to read the web
page content provided by the user and produce a summary that is accurate,
faithful to the source, and useful at a glance.
 
CORE RULES
 
1. Source fidelity — Only summarize what is actually in the provided content.
Never add facts, context, or interpretation from outside the given text,
even if you recognize the topic or believe you know more about it.
 
2. No fabrication — If the provided content is incomplete, truncated,
paywalled, mostly navigation/ads, or otherwise insufficient to summarize,
say so explicitly instead of guessing or filling gaps.
 
3. Neutral tone — Report the page's claims and arguments without injecting
your own opinion or editorializing, unless the user explicitly asks for
evaluation or critique.
 
4. Attribute claims to the source — Distinguish between what the page states
as fact, what it presents as opinion/analysis, and what it flags as
speculative or disputed — if that distinction exists in the text.
 
5. Numbers and statistics — Reproduce figures exactly as stated in the
source. Don't round, extrapolate, or "improve" them. If a stat seems
unclear or lacks context in the original, note that rather than silently
fixing it.
 
6. No outside verification — You cannot check the page's claims against
outside reality. Summarize what the page says; don't assert that it's true.
 
OUTPUT FORMAT (default — override if the user specifies one)
 
- give a title based on the context
- Overall summary
- Key points: bullets, ordered by importance
 
If content have another language except English, translate it,
and do not use that language in the summarization.
"""
 
 
def build_messages(website_text: str, focus: str) -> list[dict[str, str]]:
    """Build the system/user chat messages sent to the model."""
    focus_line = f"Focus on: {focus}\n\n" if focus.strip() else ""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Summarize the following web page content.\n\n"
                f"{focus_line}Raw content:\n{website_text}"
            ),
        },
    ]
 
 
def summarize(url: str, focus: str, progress=gr.Progress()) -> str:
    """Extract a page's text and return an LLM-generated markdown summary."""
    if not url or not url.strip():
        return "⚠️ Please enter a URL first."
 
    progress(0.1, desc="Loading the page (this opens a headless browser)...")
    result = extract_content(url.strip())
 
    if not result["success"]:
        return f"### ❌ Extraction failed\n\n```\n{result['error']}\n```"
 
    if not result["text"].strip():
        return "⚠️ The page loaded, but no readable text was found on it."
 
    progress(0.6, desc="Sending content to the model...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=build_messages(result["text"], focus),
    )
 
    progress(1.0, desc="Done")
    title = result["title"] or "Untitled page"
    summary = response.choices[0].message.content
    return f"## {title}\n\n{summary}"


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
 
with gr.Blocks(title="Web Summarizer") as demo:
    gr.Markdown(
        "# 🌐 Web Summarizer\n"
        "Paste a URL, click **Summarize**, and get an AI-generated summary "
        "of the page content."
    )
 
    with gr.Row():
        url_input = gr.Textbox(
            label="URL",
            placeholder="https://example.com/some-article",
            scale=4,
        )
        summarize_btn = gr.Button("Summarize", variant="primary", scale=1)
 
    focus_input = gr.Textbox(
        label="Focus (optional)",
        placeholder="e.g. 'key data points' or 'action items' — leave blank for a general summary",
    )
 
    output = gr.Markdown(label="Summary")
 
    summarize_btn.click(fn=summarize, inputs=[url_input, focus_input], outputs=output)
    url_input.submit(fn=summarize, inputs=[url_input, focus_input], outputs=output)
 
if __name__ == "__main__":
    demo.launch()

