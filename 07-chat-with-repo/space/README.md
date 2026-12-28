---
title: Chat with a Repo
emoji: 💬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
pinned: false
models:
  - Qwen/Qwen2.5-Coder-7B-Instruct
  - sentence-transformers/all-MiniLM-L6-v2
short_description: Ask a GitHub repo questions, get cited answers
---

# Chat with a Repo

Enter a public GitHub repository, click **Index**, and ask questions about its code. Answers link to the exact files and lines they come from.

It splits code by function and class, then combines vector search with keyword search. The code, evaluation and instructions for running it locally are on [GitHub](https://github.com/Hossein-Mosaffa/llm_projects/tree/main/07-chat-with-repo).

Everything runs inside this Space with open models: [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) writes the answers and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) makes the embeddings. No code is sent to another AI service.

Answers run on ZeroGPU and use your free daily GPU time. Signing in to Hugging Face gives you more of it. Large repos are capped at 1,500 chunks.
