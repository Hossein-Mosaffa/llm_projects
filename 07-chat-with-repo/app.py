"""Gradio web interface.  Run with:  uv run app.py"""

from __future__ import annotations

import gradio as gr

from chat import answer, format_sources, make_client
from embeddings import make_embedder
from index import build_index
from sources import load_repo

state = {"index": None, "embedder": None, "client": None}


def index_repo(source: str, rebuild: bool, progress=gr.Progress()):
    source = (source or "").strip()
    if not source:
        return "Enter a GitHub URL or a local folder path."
    try:
        state["client"] = state["client"] or make_client()
        state["embedder"] = state["embedder"] or make_embedder()
        progress(0, desc="Loading repository")
        repo = load_repo(source)
        state["index"] = build_index(repo, state["embedder"], rebuild,
                                     log=lambda m: progress(None, desc=m))
    except Exception as e:
        state["index"] = None
        return f"Error: {e}"
    return f"Indexed **{repo.name}**: {len(state['index'])} chunks. Ask away."


def respond(message: str, history: list[dict]):
    """ChatInterface callback: yields (partial answer, sources markdown)."""
    if state["index"] is None:
        yield "Index a repository first.", ""
        return
    history = [{"role": m["role"], "content": m["content"]} for m in history
               if isinstance(m.get("content"), str)]
    try:
        hits, query, stream = answer(state["client"], state["index"], state["embedder"],
                                     message, history)
        header = f"*Searching for: {query}*\n\n" if query != message else ""
        text = ""
        for piece in stream:
            text += piece
            yield header + text, ""
        yield header + text, "**Sources**\n\n" + format_sources(hits, state["index"], text)
    except Exception as e:
        yield f"Error: {e}", ""


with gr.Blocks() as demo:
    gr.Markdown("# Chat with a Repo\nAsk questions about any GitHub repository or local "
                "codebase. Answers cite the exact files and lines they come from.")
    with gr.Row():
        source = gr.Textbox(label="GitHub URL, owner/repo, or local folder", scale=4,
                            placeholder="https://github.com/owner/repo")
        rebuild = gr.Checkbox(label="Rebuild index", scale=1)
        index_btn = gr.Button("Index", variant="primary", scale=1)
    status = gr.Markdown()
    sources = gr.Markdown(render=False)
    gr.ChatInterface(
        respond,
        additional_outputs=[sources],
        examples=["What does this project do?", "Where is the main entry point?",
                  "How are errors handled?"],
    )
    sources.render()
    index_btn.click(index_repo, [source, rebuild], status)


if __name__ == "__main__":
    demo.launch()
