"""One-command uploader to publish Potato-35M (v2.0 1.08B + v3.1 Dual-Field) to Hugging Face Hub.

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
    ckpt_v2 = root / "runs" / "small_llm_35m" / "checkpoints"
    ckpt_v31 = root / "runs" / "v31_35m_fineweb" / "checkpoints"

    # Refresh code, configs, license, tokenizer, and paper PDF inside hf_release/
    shutil.copy2(root / "LICENSE", hf_dir / "LICENSE")
    shutil.copy2(root / "modeling_potato.py", hf_dir / "modeling_potato.py")
    shutil.copy2(root / "causal_pfd_v3_fast.py", hf_dir / "causal_pfd_v3_fast.py")
    shutil.copy2(root / "runs" / "small_llm_35m" / "config.json", hf_dir / "config.json")
    if (root / "runs" / "v31_35m_fineweb" / "config.json").exists():
        shutil.copy2(root / "runs" / "v31_35m_fineweb" / "config.json", hf_dir / "config_v31.json")
    shutil.copy2(root / "data" / "small_llm" / "tokenizer.json", hf_dir / "tokenizer.json")
    paper_pdf = root / "paper" / "main_v31.pdf"
    if not paper_pdf.exists():
        paper_pdf = root / "paper" / "main.pdf"
    if paper_pdf.exists():
        shutil.copy2(paper_pdf, hf_dir / "On_the_Interaction_of_Tokens_in_a_Dynamic_Field.pdf")

    api = HfApi()
    me = api.whoami()
    print(f"Authenticated on Hugging Face as: {me.get('name', me)}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    for fname in [
        "README.md",
        "LICENSE",
        "modeling_potato.py",
        "causal_pfd_v3_fast.py",
        "config.json",
        "config_v31.json",
        "tokenizer.json",
        "On_the_Interaction_of_Tokens_in_a_Dynamic_Field.pdf",
    ]:
        fpath = hf_dir / fname
        if fpath.exists():
            print(f"Uploading {fname}...")
            api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.repo_id, repo_type="model")

    uploads = []
    # Potato v3.1 Dual-Field checkpoints
    if (ckpt_v31 / "pretrain_v31_final.pt").exists():
        uploads.append((ckpt_v31 / "pretrain_v31_final.pt", "pretrain_v31_164m.pt"))
    if (ckpt_v31 / "chat_v31_final.pt").exists():
        uploads.append((ckpt_v31 / "chat_v31_final.pt", "chat_v31_final.pt"))
    elif (ckpt_v31 / "chat_v31_latest.pt").exists():
        uploads.append((ckpt_v31 / "chat_v31_latest.pt", "chat_v31_latest.pt"))

    # Potato v2.0 1.08B checkpoints
    if (ckpt_v2 / "pretrain_v3_final.pt").exists():
        uploads.append((ckpt_v2 / "pretrain_v3_final.pt", "pretrain_v2_1b.pt"))
    if (ckpt_v2 / "chat_v3_final.pt").exists():
        uploads.append((ckpt_v2 / "chat_v3_final.pt", "chat_final.pt"))
    elif (ckpt_v2 / "chat_final.pt").exists():
        uploads.append((ckpt_v2 / "chat_final.pt", "chat_final.pt"))

    for src, dst in uploads:
        print(f"Uploading {src.name} -> {dst} ({src.stat().st_size / 1e6:.1f} MB)...")
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=args.repo_id, repo_type="model")

    print(f"\nDONE! View your model at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
