# LLM Projects

A collection of projects I built to practice LLM engineering and RAG. Each folder is a self-contained project with its own README and dependencies, and most include a demo.

| # | Project | What it shows |
|---|---|---|
| 01 | [Web Summarizer](01-web-summarizer-gradio) | Scraping JavaScript pages with Selenium, source-faithful summarization, Gradio UI |
| 02 | [Streaming Chatbot](02-gradio-chatbot) | Token streaming, conversation memory, `gr.ChatInterface` |
| 03 | [FlightAI Multimodal Assistant](03-multi-modal-llm) | Tool calling with SQLite, text-to-speech, image generation |
| 04 | [Persian Audio → Meeting Notes](04-persian-meeting-notes) | Whisper on Colab GPU, LLM clean-up of Persian transcripts, 4-bit Qwen, structured notes |
| 05 | [Connect Four LLM League](05-connect-four-llm-league) | Comparing models on a reasoning task, JSON moves, Elo ratings |
| 06 | [README Generator](06-readme-generator) | Two-step LLM pipeline, validated JSON output, CLI + Gradio, unit tests |
| 07 | [Chat with a Repo](07-chat-with-repo) ([live demo](https://huggingface.co/spaces/Hossein-Mosaffa/chat-with-repo)) | RAG over code: structure-aware chunking, hybrid search (vectors + BM25), answers cited to file and line, retrieval evaluation |

## Common setup

Most projects use [uv](https://docs.astral.sh/uv/) and call models through [OpenRouter](https://openrouter.ai):

```bash
cd <project-folder>
uv sync
echo "OPENROUTER_API_KEY=your_key_here" > .env   # project 07 also needs NANOGPT_API_KEY
uv run main.py        # or app.py; some need arguments, see the project's README
```

Project 04 is a Google Colab notebook instead; its README explains how to run it.

## Tech used

Python, OpenAI-compatible APIs, Hugging Face Transformers, Whisper, Gradio, Selenium, SQLite, Chroma, BM25, bitsandbytes (4-bit quantization), pytest.
