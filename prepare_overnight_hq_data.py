"""Prepare High-IQ Overnight Continued-Pretraining & Aligned Chat SFT Data (data/small_llm_v2/).

Reuses the exact existing 16,384 ByteLevel BPE tokenizer (`data/small_llm/tokenizer.json`)
so our 35M PFD-Net v2.0 checkpoint (`pretrain_final.pt`) resumes seamlessly.

Creates under data/small_llm_v2/:
  1. pretrain_hq.bin (~440M FRESH high-IQ tokens, NO TinyStories fairy-tale bloat):
       - 300,000 FRESH FineWeb-Edu docs (skipping first 87,000 already seen in Phase 1 + Val)
       - 100,000 Cosmopedia-100k synthetic textbooks (HuggingFaceTB/cosmopedia-100k)
       - GSM8K math word problems (upsampled 3x) + Alpaca-Cleaned Q&A + SmolTalk & Everyday prose
  2. Aligned, NON-TRUNCATED Chat SFT dataset (every conversation starts cleanly at `<|user|>`!):
       - sft_aligned_train_ids.bin / mask.bin / offsets.npy
       - sft_aligned_val_ids.bin   / mask.bin / offsets.npy
     Mix: Everyday-Conversations (upsampled 8x for natural casual chatting!) +
          filtered crisp SmolTalk + Alpaca-Cleaned + GSM8K math Q&A.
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


def stream_with_retry(repo: str, cfg: str | None, split: str, skip_n: int, take_n: int, min_chars: int = 120, text_key: str = "text") -> List[str]:
    """Stream `take_n` documents after skipping `skip_n`, resilient to transient HF socket hiccups."""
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
                    if seen % 50000 == 0:
                        print(f"  [{repo}] skipped {seen:,}/{skip_n:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    continue
                txt = (row.get(text_key, "") or "").strip()
                if len(txt) >= min_chars:
                    docs.append(txt)
                    if len(docs) % 50000 == 0:
                        print(f"  [{repo}] collected {len(docs):,}/{take_n:,} docs ({time.perf_counter()-t0:.1f}s)", flush=True)
                    if len(docs) >= take_n:
                        break
            break
        except Exception as e:
            print(f"  [{repo}] transient stream error on attempt {attempt} (have {len(docs):,} docs): {e}", flush=True)
            time.sleep(3.0)
    print(f"[{repo}] finished {len(docs):,} docs in {time.perf_counter()-t0:.1f}s", flush=True)
    return docs


def extract_turns(messages: list) -> List[Tuple[str, str]]:
    turns: List[Tuple[str, str]] = []
    for m in messages:
        role = m.get("role", "")
        content = (m.get("content", "") or "").strip()
        if not content:
            continue
        if role in ("user", "assistant"):
            # Keep strict alternating user/assistant turns
            if not turns and role != "user":
                continue
            if turns and turns[-1][0] == role:
                continue
            turns.append((role, content))
    if len(turns) >= 2 and turns[-1][0] == "user":
        turns = turns[:-1]
    return turns


def encode_aligned_chat(
    turns: List[Tuple[str, str]],
    tok: Tokenizer,
    id_user: int,
    id_asst: int,
    id_end: int,
    max_len: int = 512,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Encode ONE complete aligned conversation starting strictly at <|user|>, fitting within max_len."""
    if len(turns) < 2 or turns[0][0] != "user":
        return None
    ids: List[int] = []
    mask: List[int] = []
    # Add full (user, assistant) pairs only — never leave a dangling half-turn!
    for i in range(0, len(turns) - 1, 2):
        u_role, u_txt = turns[i]
        a_role, a_txt = turns[i + 1]
        if u_role != "user" or a_role != "assistant":
            break
        u_ids = tok.encode(u_txt).ids
        a_ids = tok.encode(a_txt).ids
        pair_len = 1 + len(u_ids) + 1 + 1 + len(a_ids) + 1
        if len(ids) + pair_len > max_len:
            break
        ids.append(id_user); mask.append(0)
        ids.extend(u_ids);   mask.extend([0] * len(u_ids))
        ids.append(id_end);  mask.append(0)
        ids.append(id_asst); mask.append(0)
        ids.extend(a_ids);   mask.extend([1] * len(a_ids))
        ids.append(id_end);  mask.append(1)

    if len(ids) < 16 or sum(mask) < 6:
        return None
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)


def save_aligned_split(samples: List[Tuple[np.ndarray, np.ndarray]], out_dir: Path, prefix: str) -> None:
    offsets = np.zeros(len(samples) + 1, dtype=np.int64)
    for i, (ids, _) in enumerate(samples):
        offsets[i + 1] = offsets[i] + len(ids)
    flat_ids = np.concatenate([s[0] for s in samples])
    flat_msk = np.concatenate([s[1] for s in samples])
    flat_ids.tofile(out_dir / f"{prefix}_ids.bin")
    flat_msk.tofile(out_dir / f"{prefix}_mask.bin")
    np.save(out_dir / f"{prefix}_offsets.npy", offsets)
    print(
        f"Saved {prefix}: {len(samples):,} aligned chats | {flat_ids.size:,} tokens "
        f"(avg len={flat_ids.size/max(1,len(samples)):.1f}, asst_ratio={flat_msk.mean()*100:.1f}%)",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("data/small_llm_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file("data/small_llm/tokenizer.json")
    id_eos = tok.token_to_id("<|eos|>")
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")

    # 1. Load datasets needed for both Pretrain & Aligned SFT
    print("Loading cached SmolTalk, Alpaca-Cleaned, Everyday-Conversations, and GSM8K...", flush=True)
    ds_smol_tr = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:180000]")
    ds_smol_va = load_dataset("HuggingFaceTB/smol-smoltalk", split="test[:4000]")
    ds_alpaca = load_dataset("yahma/alpaca-cleaned", split="train")
    ds_everyday_tr = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    try:
        ds_everyday_va = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="test_sft")
    except Exception:
        ds_everyday_va = []
    ds_gsm8k = load_dataset("openai/gsm8k", "main", split="train")

    # 2. Build High-IQ Fresh Pretraining Shard (~440M tokens)
    pretrain_path = out_dir / "pretrain_hq.bin"
    if not pretrain_path.exists():
        print("\n--- Building High-IQ Continued Pretraining Corpus (data/small_llm_v2/pretrain_hq.bin) ---", flush=True)
        # 2a. Stream 100k Cosmopedia synthetic textbooks
        cosmo_docs = stream_with_retry("HuggingFaceTB/cosmopedia-100k", None, "train", skip_n=0, take_n=100000, min_chars=150)
        # 2b. Stream 280k BRAND-NEW FineWeb-Edu docs (skip first 87,000 already seen in Phase 1 + Val!)
        fw_docs = stream_with_retry("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", skip_n=87000, take_n=280000, min_chars=150)

        all_docs: List[str] = []
        all_docs.extend(cosmo_docs)
        all_docs.extend(fw_docs)

        # 2c. Add clean Q&A, math, and everyday dialogue prose
        for _ in range(3):
            for row in ds_gsm8k:
                q = row["question"].strip()
                a = row["answer"].strip()
                all_docs.append(f"Math Problem: {q}\nSolution: {a}")
        for row in ds_alpaca:
            ins = row["instruction"].strip()
            inp = row["input"].strip()
            out = row["output"].strip()
            q = f"{ins}\n{inp}" if inp else ins
            if q and out:
                all_docs.append(f"Question: {q}\nAnswer: {out}")
        for _ in range(5):
            for msgs in ds_everyday_tr["messages"]:
                turns = extract_turns(msgs)
                if len(turns) >= 2:
                    all_docs.append("\n".join(f"{'User' if r == 'user' else 'Assistant'}: {c}" for r, c in turns))
        for msgs in ds_smol_tr[40000:120000]["messages"]:
            turns = extract_turns(msgs)
            if len(turns) >= 2:
                all_docs.append("\n".join(f"{'User' if r == 'user' else 'Assistant'}: {c}" for r, c in turns[:6]))

        print(f"Shuffling and BPE-encoding {len(all_docs):,} high-IQ documents...", flush=True)
        t_enc = time.perf_counter()
        rng = np.random.default_rng(2026)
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
                if (i // bs + 1) % 30 == 0:
                    print(f"  encoded {min(i+bs, len(order)):,}/{len(order):,} docs -> {total_tokens/1e6:.1f}M tok ({time.perf_counter()-t_enc:.1f}s)", flush=True)
        print(f"Saved {pretrain_path}: {total_tokens:,} tokens ({total_tokens/1e6:.2f}M) in {time.perf_counter()-t_enc:.1f}s!", flush=True)
    else:
        n_tok = pretrain_path.stat().st_size // 2
        print(f"Reusing existing {pretrain_path} ({n_tok/1e6:.2f}M tokens)", flush=True)

    # 3. Build 100% Aligned, Non-Truncated Chat SFT Corpus
    sft_tr_off = out_dir / "sft_aligned_train_offsets.npy"
    if not sft_tr_off.exists():
        print("\n--- Building 100% Aligned, Non-Truncated Chat SFT Corpus ---", flush=True)
        t_sft = time.perf_counter()
        tr_samples: List[Tuple[np.ndarray, np.ndarray]] = []

        # 3a. Everyday casual multi-turn conversations (upsampled 10x for crisp everyday chatting!)
        ev_encoded = []
        for msgs in ds_everyday_tr["messages"]:
            enc = encode_aligned_chat(extract_turns(msgs), tok, id_user, id_asst, id_end, max_len=512)
            if enc is not None:
                ev_encoded.append(enc)
        for _ in range(10):
            tr_samples.extend(ev_encoded)
        print(f"  Added {len(ev_encoded):,} x 10 = {len(ev_encoded)*10:,} everyday casual chats", flush=True)

        # 3b. Filtered crisp SmolTalk conversations (skipping overly verbose >480 tok dumps)
        smol_kept = 0
        for msgs in ds_smol_tr["messages"]:
            turns = extract_turns(msgs)
            if len(turns) < 2:
                continue
            # Prefer clean conversational prompts (not giant pasted essays)
            if len(turns[0][1]) > 500:
                continue
            enc = encode_aligned_chat(turns, tok, id_user, id_asst, id_end, max_len=512)
            if enc is not None:
                tr_samples.append(enc)
                smol_kept += 1
        print(f"  Added {smol_kept:,} crisp aligned SmolTalk chats", flush=True)

        # 3c. Alpaca-Cleaned Q&A
        alp_kept = 0
        for row in ds_alpaca:
            ins = row["instruction"].strip()
            inp = row["input"].strip()
            out = row["output"].strip()
            q = f"{ins}\n{inp}" if inp else ins
            if not q or not out or len(q) > 500:
                continue
            enc = encode_aligned_chat([("user", q), ("assistant", out)], tok, id_user, id_asst, id_end, max_len=512)
            if enc is not None:
                tr_samples.append(enc)
                alp_kept += 1
        print(f"  Added {alp_kept:,} aligned Alpaca Q&A chats", flush=True)

        # 3d. GSM8K math explanations (upsampled 2x)
        gsm_encoded = []
        for row in ds_gsm8k:
            q = row["question"].strip()
            a = row["answer"].strip().replace("#### ", "Final Answer: ")
            enc = encode_aligned_chat([("user", q), ("assistant", a)], tok, id_user, id_asst, id_end, max_len=512)
            if enc is not None:
                gsm_encoded.append(enc)
        for _ in range(2):
            tr_samples.extend(gsm_encoded)
        print(f"  Added {len(gsm_encoded):,} x 2 = {len(gsm_encoded)*2:,} aligned GSM8K math chats", flush=True)

        rng = np.random.default_rng(777)
        perm = rng.permutation(len(tr_samples))
        tr_samples = [tr_samples[i] for i in perm]
        save_aligned_split(tr_samples, out_dir, "sft_aligned_train")

        # Validation aligned SFT (Everyday test + SmolTalk test)
        va_samples: List[Tuple[np.ndarray, np.ndarray]] = []
        if ds_everyday_va:
            for msgs in ds_everyday_va["messages"]:
                enc = encode_aligned_chat(extract_turns(msgs), tok, id_user, id_asst, id_end, max_len=512)
                if enc is not None:
                    va_samples.append(enc)
        for msgs in ds_smol_va["messages"]:
            turns = extract_turns(msgs)
            if len(turns) >= 2 and len(turns[0][1]) <= 500:
                enc = encode_aligned_chat(turns, tok, id_user, id_asst, id_end, max_len=512)
                if enc is not None:
                    va_samples.append(enc)
        save_aligned_split(va_samples, out_dir, "sft_aligned_val")
        print(f"Aligned SFT corpus built in {time.perf_counter()-t_sft:.1f}s!", flush=True)

    print(f"\nALL OVERNIGHT DATA READY in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
