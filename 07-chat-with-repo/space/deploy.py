"""Create or update the Hugging Face Space. It runs on ZeroGPU and needs no API keys.

    uv run hf auth login
    uv run space/deploy.py <username>/chat-with-repo
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent

# Listed by name, so .env and saved indexes can never be uploaded by accident.
FILES = {
    "README.md": "space/README.md",
    "requirements.txt": "space/requirements.txt",
    **{f: f for f in ("app.py", "chat.py", "chunker.py", "embeddings.py", "index.py",
                       "local_llm.py", "sources.py")},
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("space", help="<username>/<space-name>")
    p.add_argument("--private", action="store_true", help="create the Space as private")
    args = p.parse_args()

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio",
                    space_hardware="zero-a10g",      # the API name for ZeroGPU
                    private=args.private, exist_ok=True)
    api.create_commit(
        args.space, repo_type="space", commit_message="Update app",
        operations=[CommitOperationAdd(path_in_repo=dst, path_or_fileobj=ROOT / src)
                    for dst, src in FILES.items()],
    )
    url = f"https://huggingface.co/spaces/{args.space}"
    print(f"Uploaded to {url}\nThe first build downloads the models, so give it several minutes.")


if __name__ == "__main__":
    main()
