"""Prepare Data & 16k BPE Tokenizer for 35M PFD-Net v2.0 Small LLM (Pretrain + Chat SFT).

Creates under data/small_llm/:
  - tokenizer.json          (16,384-vocab ByteLevel BPE with chat special tokens)
  - pretrain_train.bin      (uint16, ~200M high-density tokens: FineWeb-Edu + TinyStories + Q&A prose)
  - pretrain_val_fw.bin     (uint16, ~2M pure held-out FineWeb-Edu validation tokens)
  - sft_train_ids.bin       (uint16, packed multi-turn SmolTalk + Alpaca-Cleaned chat sequences)
  - sft_train_mask.bin      (uint8, 1 ONLY on assistant response tokens -> clean Chat SFT loss!)
  - sft_val_ids.bin / mask  (held-out SmolTalk test split for SFT validation)

Special tokens:
  0: <|eos|>
  1: <|user|>
  2: <|assistant|>
  3: <|end|>
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["<|eos|>", "<|user|>", "<|assistant|>", "<|end|>"]


def stream_fineweb_edu(n_train_docs: int = 85000, n_val_docs: int = 2000) -> Tuple[List[str], List[str]]:
    """Stream clean textbook English documents from FineWeb-Edu sample-10BT."""
    total = n_train_docs + n_val_docs
    print(f"Streaming {total:,} FineWeb-Edu (sample-10BT) documents...", flush=True)
    t0 = time.perf_counter()
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs: List[str] = []
    for idx, row in enumerate(ds):
        txt = row.get("text", "").strip()
        if len(txt) >= 120:
            docs.append(txt)
        if len(docs) >= total:
            break
        if len(docs) % 20000 == 0:
            print(f"  streamed {len(docs):,}/{total:,} docs ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"Streamed {len(docs):,} FineWeb-Edu docs in {time.perf_counter()-t0:.1f}s", flush=True)
    return docs[:n_train_docs], docs[n_train_docs : n_train_docs + n_val_docs]


def format_smoltalk_messages(messages: list) -> List[Tuple[str, str]]:
    """Extract clean (role, content) turns from SmolTalk messages list."""
    turns: List[Tuple[str, str]] = []
    for m in messages:
        role = m.get("role", "")
        content = (m.get("content", "") or "").strip()
        if not content:
            continue
        if role in ("user", "assistant"):
            turns.append((role, content))
    return turns


def encode_chat_sample(
    turns: List[Tuple[str, str]],
    tok: Tokenizer,
    id_user: int,
    id_asst: int,
    id_end: int,
    id_eos: int,
    max_len: int = 512,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Encode a multi-turn conversation into (ids, assistant_mask) with mask=1 ONLY on assistant tokens."""
    if len(turns) < 2 or turns[0][0] != "user":
        return None
    ids: List[int] = []
    mask: List[int] = []
    for role, content in turns:
        prefix = id_user if role == "user" else id_asst
        c_ids = tok.encode(content).ids
        if len(ids) + len(c_ids) + 3 > max_len:
            break
        ids.append(prefix)
        mask.append(0)
        ids.extend(c_ids)
        mask.extend([1 if role == "assistant" else 0] * len(c_ids))
        ids.append(id_end)
        mask.append(1 if role == "assistant" else 0)
    if sum(mask) < 8:
        return None
    ids.append(id_eos)
    mask.append(0)
    return np.array(ids, dtype=np.uint16), np.array(mask, dtype=np.uint8)


def main() -> None:
    out_dir = Path("data/small_llm")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    t0 = time.perf_counter()
    # 1. Load local cached datasets
    print("Loading cached TinyStories, SmolTalk, and Alpaca-Cleaned...", flush=True)
    ds_ts = load_dataset("roneneldan/TinyStories", split="train[:200000]")
    ds_smol_tr = load_dataset("HuggingFaceTB/smol-smoltalk", split="train[:140000]")
    ds_smol_va = load_dataset("HuggingFaceTB/smol-smoltalk", split="test[:4000]")
    ds_alpaca = load_dataset("yahma/alpaca-cleaned", split="train")

    # 2. Stream FineWeb-Edu
    fw_train, fw_val = stream_fineweb_edu(n_train_docs=85000, n_val_docs=2000)

    # 3. Train 16,384-vocab ByteLevel BPE tokenizer
    if not tok_path.exists():
        print("Training 16,384-vocab ByteLevel BPE tokenizer...", flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(
            vocab_size=16384,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
        )

        def tok_iter():
            for i in range(0, min(40000, len(fw_train)), 2000):
                yield fw_train[i : i + 2000]
            for i in range(0, 40000, 2000):
                yield ds_ts[i : i + 2000]["text"]
            for i in range(0, 30000, 2000):
                batch = []
                for msgs in ds_smol_tr[i : i + 2000]["messages"]:
                    batch.append("\n".join(m.get("content", "") for m in msgs))
                yield batch

        tok.train_from_iterator(tok_iter(), trainer=trainer)
        tok.save(str(tok_path))
        print(f"Saved tokenizer (vocab={tok.get_vocab_size()}) in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        tok = Tokenizer.from_file(str(tok_path))
        print(f"Loaded existing tokenizer (vocab={tok.get_vocab_size()})", flush=True)

    id_eos = tok.token_to_id("<|eos|>")
    id_user = tok.token_to_id("<|user|>")
    id_asst = tok.token_to_id("<|assistant|>")
    id_end = tok.token_to_id("<|end|>")

    # 4. Encode held-out FineWeb-Edu validation shard
    val_fw_path = out_dir / "pretrain_val_fw.bin"
    if not val_fw_path.exists():
        chunks = [np.array(e.ids + [id_eos], dtype=np.uint16) for e in tok.encode_batch(fw_val)]
        arr = np.concatenate(chunks)
        arr.tofile(val_fw_path)
        print(f"Saved FineWeb-Edu Val: {arr.size:,} tokens -> {val_fw_path}", flush=True)

    # 5. Encode Pretraining corpus (shuffled doc-level mix: FineWeb-Edu + TinyStories + QA prose)
    pretrain_path = out_dir / "pretrain_train.bin"
    if not pretrain_path.exists():
        print("Encoding pretraining corpus (FineWeb-Edu + TinyStories + QA prose)...", flush=True)
        t1 = time.perf_counter()
        all_docs: List[str] = []
        all_docs.extend(fw_train)
        all_docs.extend(ds_ts["text"])
        # Add Alpaca as clean Question/Answer prose for factual/instruction pretraining signal
        for row in ds_alpaca:
            ins = row["instruction"].strip()
            inp = row["input"].strip()
            out = row["output"].strip()
            q = f"{ins}\n{inp}" if inp else ins
            all_docs.append(f"Question: {q}\nAnswer: {out}")
        # Add 40k SmolTalk conversations as clean dialogue prose during pretraining
        for msgs in ds_smol_tr[:40000]["messages"]:
            turns = format_smoltalk_messages(msgs)
            if len(turns) >= 2:
                lines = [f"{'User' if r == 'user' else 'Assistant'}: {c}" for r, c in turns[:4]]
                all_docs.append("\n".join(lines))

        rng = np.random.default_rng(42)
        order = rng.permutation(len(all_docs))
        chunks = []
        bs = 4096
        for i in range(0, len(order), bs):
            batch_txt = [all_docs[j] for j in order[i : i + bs]]
            for e in tok.encode_batch(batch_txt):
                chunks.append(np.array(e.ids + [id_eos], dtype=np.uint16))
        arr = np.concatenate(chunks)
        arr.tofile(pretrain_path)
        print(f"Saved Pretrain Train: {arr.size:,} tokens ({len(all_docs):,} docs) in {time.perf_counter()-t1:.1f}s", flush=True)

    # 6. Encode Chat SFT corpus (SmolTalk + Alpaca-Cleaned with exact assistant-only loss masks!)
    sft_tr_ids_p = out_dir / "sft_train_ids.bin"
    sft_tr_msk_p = out_dir / "sft_train_mask.bin"
    sft_va_ids_p = out_dir / "sft_val_ids.bin"
    sft_va_msk_p = out_dir / "sft_val_mask.bin"

    if not sft_tr_ids_p.exists():
        print("Encoding Chat SFT corpus (SmolTalk 140k + Alpaca-Cleaned 51k)...", flush=True)
        t2 = time.perf_counter()
        sft_turns: List[List[Tuple[str, str]]] = []
        for msgs in ds_smol_tr["messages"]:
            t_list = format_smoltalk_messages(msgs)
            if len(t_list) >= 2:
                sft_turns.append(t_list)
        for row in ds_alpaca:
            ins = row["instruction"].strip()
            inp = row["input"].strip()
            out = row["output"].strip()
            q = f"{ins}\n{inp}" if inp else ins
            if q and out:
                sft_turns.append([("user", q), ("assistant", out)])

        rng = np.random.default_rng(123)
        perm = rng.permutation(len(sft_turns))
        id_chunks, msk_chunks = [], []
        kept = 0
        for idx in perm:
            res = encode_chat_sample(sft_turns[idx], tok, id_user, id_asst, id_end, id_eos, max_len=512)
            if res is not None:
                id_chunks.append(res[0])
                msk_chunks.append(res[1])
                kept += 1
        tr_ids = np.concatenate(id_chunks)
        tr_msk = np.concatenate(msk_chunks)
        tr_ids.tofile(sft_tr_ids_p)
        tr_msk.tofile(sft_tr_msk_p)
        print(f"Saved SFT Train: {tr_ids.size:,} tokens ({kept:,} chats, asst_ratio={tr_msk.mean()*100:.1f}%) in {time.perf_counter()-t2:.1f}s", flush=True)

        # Validation SFT
        va_id_c, va_mk_c = [], []
        for msgs in ds_smol_va["messages"]:
            res = encode_chat_sample(format_smoltalk_messages(msgs), tok, id_user, id_asst, id_end, id_eos, max_len=512)
            if res is not None:
                va_id_c.append(res[0])
                va_mk_c.append(res[1])
        va_ids = np.concatenate(va_id_c)
        va_msk = np.concatenate(va_mk_c)
        va_ids.tofile(sft_va_ids_p)
        va_msk.tofile(sft_va_msk_p)
        print(f"Saved SFT Val:   {va_ids.size:,} tokens", flush=True)

    print(f"\nAll data prepared in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
