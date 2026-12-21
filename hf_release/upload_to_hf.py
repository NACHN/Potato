"""One-command uploader to publish Potato-35M weights & model card to Hugging Face Hub.

Usage:
  1. Log in once:  hf auth login   (or set HF_TOKEN env var)
  2. Upload:       python hf_release/upload_to_hf.py --repo-id NACHN/Potato-35M
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. NACHN/Potato-35M")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    hf_dir = root / "hf_release"
    ckpt_dir = root / "runs" / "small_llm_35m" / "checkpoints"

    # Refresh code/config/license/tokenizer inside hf_release/
    shutil.copy2(root / "LICENSE", hf_dir / "LICENSE")
    shutil.copy2(root / "modeling_potato.py", hf_dir / "modeling_potato.py")
    shutil.copy2(root / "runs" / "small_llm_35m" / "config.json", hf_dir / "config.json")
    shutil.copy2(root / "data" / "small_llm" / "tokenizer.json", hf_dir / "tokenizer.json")
    if (root / "paper" / "main.pdf").exists():
        shutil.copy2(root / "paper" / "main.pdf", hf_dir / "On_the_Interaction_of_Tokens_in_a_Dynamic_Field.pdf")

    api = HfApi()
    me = api.whoami()
    print(f"Authenticated on Hugging Face as: {me.get('name', me)}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    # Upload lightweight model card, code, tokenizer, config, paper PDF
    for fname in [
        "README.md",
        "LICENSE",
        "modeling_potato.py",
        "config.json",
        "tokenizer.json",
        "On_the_Interaction_of_Tokens_in_a_Dynamic_Field.pdf",
    ]:
        fpath = hf_dir / fname
        if fpath.exists():
            print(f"Uploading {fname}...")
            api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.repo_id, repo_type="model")

    # Upload checkpoints (automatically picking chat_v3_final.pt if SFT finished, else chat_final.pt)
    uploads = []
    if (ckpt_dir / "pretrain_v3_final.pt").exists():
        uploads.append((ckpt_dir / "pretrain_v3_final.pt", "pretrain_v3_1b.pt"))
    if (ckpt_dir / "pretrain_v2_final.pt").exists():
        uploads.append((ckpt_dir / "pretrain_v2_final.pt", "pretrain_v2_573m.pt"))
    if (ckpt_dir / "chat_v3_final.pt").exists():
        uploads.append((ckpt_dir / "chat_v3_final.pt", "chat_final.pt"))
        print("Detected completed v3 (1.08B + 1024-len SFT) checkpoint: chat_v3_final.pt -> chat_final.pt!")
    elif (ckpt_dir / "chat_final.pt").exists():
        uploads.append((ckpt_dir / "chat_final.pt", "chat_final.pt"))
        print("Uploading current chat_final.pt (re-run this script once v3 SFT completes to update chat_final.pt).")

    for src, dst in uploads:
        print(f"Uploading {src.name} -> {dst} ({src.stat().st_size / 1e6:.1f} MB)...")
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=args.repo_id, repo_type="model")

    print(f"\nDONE! View your model at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
