"""Prepare v3 Fresh High-IQ Corpus (~560M tokens) + 1024-Length Aligned Chat SFT (data/small_llm_v3/).

Reuses `data/small_llm/tokenizer.json` (16,384 ByteLevel BPE) so `pretrain_v2_final.pt` resumes seamlessly.

Creates under data/small_llm_v3/:
  1. pretrain_v3.bin (~560M BRAND-NEW unseen high-IQ tokens):
       - 160,000 Simple English Wikipedia articles (clean, dense factual knowledge)
       - 140,000 Standard English Wikipedia articles (deep encyclopedia knowledge)
       - 250,000 FRESH FineWeb-Edu docs (skipping first 367,000 already seen in v1 + v2 + Val!)
       -  45,000 FineMath-4+ textbook math docs + 100,000 Orca-Math step-by-step word problems
       -  18,000 Python Code Instructions (3x) + unseen SmolTalk dialogue prose
  2. 1024-Length Aligned, Non-Truncated Chat SFT (`sft_1024_train_*` & `sft_1024_val_*`):
       - Every sample starts strictly at `<|user|>`, max_len=1024 (2x longer than v2!)
       - Mix: Everyday-Conversations (10x) + SmolTalk (up to 1024 tok) + Alpaca-Cleaned +
              Python Code Instructions (2x) + Orca-Math (25k) + GSM8K
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from prepare_overnight_hq_data import encode_aligned_chat, extract_turns, save_aligned_split


def stream_docs_retry(
    repo: str,
    cfg: str | None,
    split: str,
    skip_n: int,
    take_n: int,
    format_fn,
    min_chars: int = 120,
) -> List[str]:
    t0 = time.perf_counter()
    docs: List[str] = []
    seen = 0
    attempt = 0
    while len(docs) < take_n and attempt < 5:
        attempt += 1
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            if seen > 0:
                ds = ds.skip(seen)
            for row in ds:
                seen += 1
                if seen <= skip_n:
                    if seen % 100000 == 0:
                        print(f"  [{repo}] skipped {seen:,}/{skip_n:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    continue
                txt = format_fn(row)
                if len(txt) >= min_chars:
                    docs.append(txt)
                    if len(docs) % 50000 == 0:
                        print(f"  [{repo}] collected {len(docs):,}/{take_n:,} docs ({time.perf_counter()-t0:.1f}s)", flush=True)
                    if len(docs) >= take_n:
                        break
            break
        except Exception as e:
            print(f"  [{repo}] transient stream error attempt {attempt} (have {len(docs):,}): {e}", flush=True)
            time.sleep(3.0)
    print(f"[{repo} ({cfg})] finished {len(docs):,} docs in {time.perf_counter()-t0:.1f}s", flush=True)
    return docs


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("data/small_llm_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file("data/small_llm/tokenizer.json")
    id_eos = tok.token_to_id("<|eos|>")
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")

    # Load fast cached / compact datasets needed for both Pretrain & 1024-len SFT
    print("Loading SmolTalk, Alpaca, Everyday-Conversations, GSM8K, Python-18k...", flush=True)
    ds_smol_tr = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:240000]")
    ds_smol_va = load_dataset("HuggingFaceTB/smol-smoltalk", split="test[:4000]")
    ds_alpaca = load_dataset("yahma/alpaca-cleaned", split="train")
    ds_everyday_tr = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    try:
        ds_everyday_va = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="test_sft")
    except Exception:
        ds_everyday_va = []
    ds_gsm8k = load_dataset("openai/gsm8k", "main", split="train")
    ds_python = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")

    # 1. Build v3 Brand-New Pretraining Corpus (~560M tokens)
    pretrain_path = out_dir / "pretrain_v3.bin"
    orca_cache: List[Tuple[str, str]] = []

    if not pretrain_path.exists():
        print("\n--- Building v3 Fresh High-IQ Pretraining Corpus (Wikipedia + FineWeb-Edu + FineMath + Orca-Math + Python) ---", flush=True)

        def fmt_wiki(row: dict) -> str:
            title = (row.get("title", "") or "").strip()
            txt = (row.get("text", "") or "").strip()
            return f"{title}\n\n{txt}" if title else txt

        def fmt_text(row: dict) -> str:
            return (row.get("text", "") or "").strip()

        def fmt_orca(row: dict) -> str:
            q = (row.get("question", "") or "").strip()
            a = (row.get("answer", "") or "").strip()
            if q and a:
                if len(orca_cache) < 25000:
                    orca_cache.append((q, a))
                return f"Math Problem: {q}\nSolution: {a}"
            return ""

        wiki_simple = stream_docs_retry("wikimedia/wikipedia", "20231101.simple", "train", skip_n=0, take_n=160000, format_fn=fmt_wiki, min_chars=150)
        wiki_en = stream_docs_retry("wikimedia/wikipedia", "20231101.en", "train", skip_n=0, take_n=140000, format_fn=fmt_wiki, min_chars=300)
        finemath = stream_docs_retry("HuggingFaceTB/finemath", "finemath-4plus", "train", skip_n=0, take_n=45000, format_fn=fmt_text, min_chars=200)
        orca_docs = stream_docs_retry("microsoft/orca-math-word-problems-200k", None, "train", skip_n=0, take_n=100000, format_fn=fmt_orca, min_chars=80)
        fw_fresh = stream_docs_retry("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", skip_n=367000, take_n=250000, format_fn=fmt_text, min_chars=150)

        all_docs: List[str] = []
        all_docs.extend(wiki_simple)
        all_docs.extend(wiki_en)
        all_docs.extend(finemath)
        all_docs.extend(orca_docs)
        all_docs.extend(fw_fresh)

        # Clean Python code Q&A prose (3x)
        for _ in range(3):
            for row in ds_python:
                ins = (row.get("instruction", "") or "").strip()
                inp = (row.get("input", "") or "").strip()
                out = (row.get("output", "") or "").strip()
                q = f"{ins}\n{inp}" if inp else ins
                if q and out:
                    all_docs.append(f"Python Task: {q}\nSolution:\n{out}")

        # Unseen SmolTalk dialogue prose [120k:200k]
        for msgs in ds_smol_tr[120000:200000]["messages"]:
            turns = extract_turns(msgs)
            if len(turns) >= 2:
                all_docs.append("\n".join(f"{'User' if r == 'user' else 'Assistant'}: {c}" for r, c in turns[:6]))

        print(f"Shuffling and BPE-encoding {len(all_docs):,} brand-new v3 documents...", flush=True)
        t_enc = time.perf_counter()
        rng = np.random.default_rng(3030)
        order = rng.permutation(len(all_docs))
        bs = 4096
        total_tokens = 0
        with open(pretrain_path, "wb") as f_out:
            for i in range(0, len(order), bs):
                batch_txt = [all_docs[j] for j in order[i : i + bs]]
                chunks = [np.array(e.ids + [id_eos], dtype=np.uint16) for e in tok.encode_batch(batch_txt)]
                arr = np.concatenate(chunks)
                arr.tofile(f_out)
                total_tokens += arr.size
                if (i // bs + 1) % 35 == 0:
                    print(f"  encoded {min(i+bs, len(order)):,}/{len(order):,} docs -> {total_tokens/1e6:.1f}M tok ({time.perf_counter()-t_enc:.1f}s)", flush=True)
        print(f"Saved {pretrain_path}: {total_tokens:,} tokens ({total_tokens/1e6:.2f}M) in {time.perf_counter()-t_enc:.1f}s!", flush=True)
    else:
        print(f"Reusing existing {pretrain_path} ({pretrain_path.stat().st_size // 2 / 1e6:.2f}M tokens)", flush=True)

    # 2. Build 1024-Length Aligned, Non-Truncated Chat SFT Corpus
    sft_off = out_dir / "sft_1024_train_offsets.npy"
    if not sft_off.exists():
        print("\n--- Building 1024-Length Aligned Chat SFT Corpus ---", flush=True)
        t_sft = time.perf_counter()
        if not orca_cache:
            ds_om = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
            for idx, row in enumerate(ds_om):
                if idx >= 25000:
                    break
                q = (row.get("question", "") or "").strip()
                a = (row.get("answer", "") or "").strip()
                if q and a:
                    orca_cache.append((q, a))

        tr_samples: List[Tuple[np.ndarray, np.ndarray]] = []

        # Everyday casual multi-turn chats (10x)
        ev_enc = []
        for msgs in ds_everyday_tr["messages"]:
            enc = encode_aligned_chat(extract_turns(msgs), tok, id_user, id_asst, id_end, max_len=1024)
            if enc is not None:
                ev_enc.append(enc)
        for _ in range(10):
            tr_samples.extend(ev_enc)
        print(f"  Added {len(ev_enc):,} x 10 = {len(ev_enc)*10:,} everyday chats (up to 1024 tok)", flush=True)

        # SmolTalk up to 1024 tokens (clean prompts <= 800 chars, rich multi-turn & detailed answers!)
        smol_kept = 0
        for msgs in ds_smol_tr["messages"]:
            turns = extract_turns(msgs)
            if len(turns) < 2 or len(turns[0][1]) > 800:
                continue
            enc = encode_aligned_chat(turns, tok, id_user, id_asst, id_end, max_len=1024)
            if enc is not None:
                tr_samples.append(enc)
                smol_kept += 1
        print(f"  Added {smol_kept:,} aligned SmolTalk chats (up to 1024 tok)", flush=True)

        # Alpaca-Cleaned Q&A
        alp_kept = 0
        for row in ds_alpaca:
            ins = row["instruction"].strip()
            inp = row["input"].strip()
            out = row["output"].strip()
            q = f"{ins}\n{inp}" if inp else ins
            if not q or not out or len(q) > 700:
                continue
            enc = encode_aligned_chat([("user", q), ("assistant", out)], tok, id_user, id_asst, id_end, max_len=1024)
            if enc is not None:
                tr_samples.append(enc)
                alp_kept += 1
        print(f"  Added {alp_kept:,} aligned Alpaca Q&A chats", flush=True)

        # Python Code Instructions (2x)
        py_enc = []
        for row in ds_python:
            ins = (row.get("instruction", "") or "").strip()
            inp = (row.get("input", "") or "").strip()
            out = (row.get("output", "") or "").strip()
            q = f"{ins}\n{inp}" if inp else ins
            if q and out and len(q) <= 700:
                enc = encode_aligned_chat([("user", q), ("assistant", out)], tok, id_user, id_asst, id_end, max_len=1024)
                if enc is not None:
                    py_enc.append(enc)
        for _ in range(2):
            tr_samples.extend(py_enc)
        print(f"  Added {len(py_enc):,} x 2 = {len(py_enc)*2:,} aligned Python coding chats", flush=True)

        # Orca-Math (25k) + GSM8K (7.5k)
        math_kept = 0
        for q, a in orca_cache:
            enc = encode_aligned_chat([("user", q), ("assistant", a)], tok, id_user, id_asst, id_end, max_len=1024)
            if enc is not None:
                tr_samples.append(enc)
                math_kept += 1
        for row in ds_gsm8k:
            q = row["question"].strip()
            a = row["answer"].strip().replace("#### ", "Final Answer: ")
            enc = encode_aligned_chat([("user", q), ("assistant", a)], tok, id_user, id_asst, id_end, max_len=1024)
            if enc is not None:
                tr_samples.append(enc)
                math_kept += 1
        print(f"  Added {math_kept:,} aligned Math (Orca-Math + GSM8K) chats", flush=True)

        rng = np.random.default_rng(909)
        perm = rng.permutation(len(tr_samples))
        tr_samples = [tr_samples[i] for i in perm]
        save_aligned_split(tr_samples, out_dir, "sft_1024_train")

        # Validation 1024-len SFT
        va_samples: List[Tuple[np.ndarray, np.ndarray]] = []
        if ds_everyday_va:
            for msgs in ds_everyday_va["messages"]:
                enc = encode_aligned_chat(extract_turns(msgs), tok, id_user, id_asst, id_end, max_len=1024)
                if enc is not None:
                    va_samples.append(enc)
        for msgs in ds_smol_va["messages"]:
            turns = extract_turns(msgs)
            if len(turns) >= 2 and len(turns[0][1]) <= 800:
                enc = encode_aligned_chat(turns, tok, id_user, id_asst, id_end, max_len=1024)
                if enc is not None:
                    va_samples.append(enc)
        save_aligned_split(va_samples, out_dir, "sft_1024_val")
        print(f"1024-len Aligned SFT built in {time.perf_counter()-t_sft:.1f}s!", flush=True)

    print(f"\nALL v3 1B DATA READY in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
