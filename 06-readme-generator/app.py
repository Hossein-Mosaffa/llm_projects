"""Gradio web interface.

Run with:  uv run app.py   then open the local URL it prints.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

import llm
from sources import load_repo


def generate(source: str, model: str, max_files: int, use_llm_select: bool):
    """Generator for Gradio: yields (status, files_md, readme_md, download_file)."""
    source = (source or "").strip()
    if not source:
        yield "Enter a GitHub URL or a local folder path.", "", "", None
        return

    try:
        client = llm.make_client()
        yield "Loading repository...", "", "", None
        repo = load_repo(source)
    except Exception as e:
        yield f"Error: {e}", "", "", None
        return
    if not repo.files:
        yield "No readable files found.", "", "", None
        return

    model = (model or "").strip() or llm.DEFAULT_MODEL
    max_files = int(max_files)
    yield f"Found {len(repo.files)} files. Choosing the important ones...", "", "", None
    if use_llm_select:
        paths, used_llm = llm.select_files(client, model, repo.name, repo.description,
                                           repo.files, max_files)
    else:
        paths, used_llm = llm.heuristic_select(repo.files, max_files), False

    contents, skipped = llm.build_contents(repo.read, paths)
    method = "chosen by the LLM" if used_llm else "chosen by heuristic"
    files_md = f"**Files sent to the model ({method}):**\n\n" + "\n".join(
        f"- `{p}`" + (" (skipped)" if p in skipped else "") for p in paths)

    text = ""
    try:
        for chunk in llm.write_readme(client, model, repo.name, repo.description,
                                      repo.files, contents):
            text += chunk
            yield "Writing README...", files_md, text, None
    except Exception as e:
        yield f"Model call failed: {e}", files_md, text, None
        return

    if not text.strip():
        yield "The model returned an empty response. Try another model.", files_md, "", None
        return

    final = llm.clean_markdown(text)
    out_dir = Path(tempfile.mkdtemp(prefix="readme_"))
    out_file = out_dir / "README.md"
    out_file.write_text(final, encoding="utf-8")
    yield "Done. Review the README before committing it.", files_md, final, str(out_file)


with gr.Blocks(title="README Generator") as demo:
    gr.Markdown("# README Generator\nPoint it at a GitHub repo or a local folder "
                "and get a draft README.md based on the actual code.")
    with gr.Row():
        source = gr.Textbox(label="GitHub URL, owner/repo, or local folder",
                            placeholder="https://github.com/owner/repo", scale=3)
        model = gr.Textbox(label="OpenRouter model", value=llm.DEFAULT_MODEL, scale=2)
    with gr.Row():
        max_files = gr.Slider(3, 30, value=12, step=1, label="Max files to send")
        use_llm = gr.Checkbox(value=True, label="Let the LLM choose files")
    button = gr.Button("Generate README", variant="primary")
    status = gr.Markdown()
    files_md = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Preview"):
            preview = gr.Markdown()
        with gr.Tab("Markdown source"):
            source_view = gr.Code(language="markdown")
    download = gr.File(label="Download README.md")

    button.click(
        generate, [source, model, max_files, use_llm], [status, files_md, preview, download]
    ).then(lambda md: md, preview, source_view)


if __name__ == "__main__":
    demo.launch()
