"""Gradio web interface.  Run with:  uv run app.py

The same file runs on Hugging Face Spaces, with open models instead of APIs. Strangers use
it there, so it accepts GitHub URLs only (a local path would expose the server's files) and
ignores GITHUB_TOKEN (it could expose your private repos).
"""

from __future__ import annotations

import os
import threading

import gradio as gr

from chat import answer, format_sources, make_client
from embeddings import make_embedder
from index import build_index
from sources import GitHubRepo, load_repo

ON_SPACE = bool(os.getenv("SPACE_ID"))    # set by Hugging Face
MAX_QUESTION_CHARS = 2_000

services = {"client": None, "embedder": None}   # shared by everyone
indexes = {}                                    # browser session -> its RepoIndex
lock = threading.Lock()


def get_services():
    with lock:
        services["client"] = services["client"] or make_client()
        services["embedder"] = services["embedder"] or make_embedder()
    return services["client"], services["embedder"]


def index_repo(source: str, rebuild: bool, request: gr.Request, progress=gr.Progress()):
    source = (source or "").strip()
    if not source:
        return "Enter a GitHub URL." if ON_SPACE else "Enter a GitHub URL or a local folder path."
    indexes.pop(request.session_hash, None)
    try:
        _, embedder = get_services()
        progress(0, desc="Loading repository")
        repo = GitHubRepo(source, use_env_token=False) if ON_SPACE else load_repo(source)
        # Rebuilding deletes the saved index, which another visitor may be using.
        index = build_index(repo, embedder, rebuild and not ON_SPACE,
                            log=lambda m: progress(None, desc=m))
    except Exception as e:
        return f"Error: {e}"
    indexes[request.session_hash] = index
    return f"Indexed **{repo.name}**: {len(index)} chunks. Ask away."


def message_text(content) -> str:
    """Gradio 6 sends message content as a list of parts; older versions send a string."""
    if isinstance(content, str):
        return content
    return "\n".join(p["text"] for p in content or []
                     if isinstance(p, dict) and isinstance(p.get("text"), str))


def respond(message: str, history: list[dict], request: gr.Request):
    """ChatInterface callback: yields (partial answer, sources markdown)."""
    index = indexes.get(request.session_hash)
    if index is None:
        yield "Index a repository first.", ""
        return
    if ON_SPACE and len(message) > MAX_QUESTION_CHARS:
        yield f"Please keep questions under {MAX_QUESTION_CHARS} characters.", ""
        return
    history = [{"role": m["role"], "content": text} for m in history
               if (text := message_text(m.get("content")))]
    try:
        client, embedder = get_services()
        hits, query, stream = answer(client, index, embedder, message, history)
        header = f"*Searching for: {query}*\n\n" if query != message else ""
        text = ""
        for piece in stream:
            text += piece
            yield header + text, ""
        yield header + text, "**Sources**\n\n" + format_sources(hits, index, text)
    except Exception as e:
        yield f"Error: {e}", ""


def forget_session(request: gr.Request):
    indexes.pop(request.session_hash, None)


with gr.Blocks(title="Chat with a Repo") as demo:
    gr.Markdown("# Chat with a Repo\nAsk questions about any "
                f"{'public GitHub repository' if ON_SPACE else 'GitHub repository or local codebase'}. "
                "Answers cite the exact files and lines they come from.")
    with gr.Row():
        source = gr.Textbox(label="GitHub URL or owner/repo" if ON_SPACE
                            else "GitHub URL, owner/repo, or local folder",
                            scale=4, placeholder="https://github.com/owner/repo")
        rebuild = gr.Checkbox(label="Rebuild index", scale=1, visible=not ON_SPACE)
        index_btn = gr.Button("Index", variant="primary", scale=1)
    status = gr.Markdown()
    sources = gr.Markdown(render=False)
    gr.ChatInterface(
        respond,
        additional_outputs=[sources],
        examples=["What does this project do?", "Where is the main entry point?",
                  "How are errors handled?"],
        cache_examples=False,       # Spaces would otherwise run them at startup
        concurrency_limit=4,
    )
    sources.render()
    # One at a time, so two visitors can't build the same index at once.
    gr.on([index_btn.click, source.submit], index_repo, [source, rebuild], status,
          concurrency_limit=1)
    demo.unload(forget_session)


if ON_SPACE:
    get_services()      # load the models at startup, as ZeroGPU requires

if __name__ == "__main__":
    demo.launch()
