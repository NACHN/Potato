"""Prepare TinyStories BPE tokenizer (vocab=4096) and uint16 binary token shards.

Creates under data/tinystories/:
  - tokenizer.json   (4096-vocab ByteLevel BPE trained on TinyStories)
  - train.bin        (uint16 token array, ~30M tokens from 150k stories)
  - val.bin          (uint16 token array, ~4M tokens from validation split)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


def main() -> None:
    out_dir = Path("data/tinystories")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    t0 = time.perf_counter()
    print("Loading cached TinyStories dataset...", flush=True)
    ds_train = load_dataset("roneneldan/TinyStories", split="train[:150000]")
    ds_val = load_dataset("roneneldan/TinyStories", split="validation")
    print(f"Loaded {len(ds_train):,} train stories, {len(ds_val):,} val stories ({time.perf_counter()-t0:.1f}s)", flush=True)

    if not tok_path.exists():
        print("Training 4096-vocab ByteLevel BPE tokenizer...", flush=True)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(
            vocab_size=4096,
            min_frequency=2,
            special_tokens=["<|eos|>"],
        )

        def batch_iter(bs: int = 2000):
            for i in range(0, min(50000, len(ds_train)), bs):
                yield ds_train[i : i + bs]["text"]

        tok.train_from_iterator(batch_iter(), trainer=trainer)
        tok.save(str(tok_path))
        print(f"Saved tokenizer to {tok_path} (vocab={tok.get_vocab_size()}, {time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        tok = Tokenizer.from_file(str(tok_path))
        print(f"Loaded existing tokenizer (vocab={tok.get_vocab_size()})", flush=True)

    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id is not None

    def encode_split(ds, dst: Path, label: str) -> None:
        t1 = time.perf_counter()
        chunks = []
        bs = 2048
        for i in range(0, len(ds), bs):
            texts = ds[i : i + bs]["text"]
            encs = tok.encode_batch(texts)
            for e in encs:
                chunks.append(np.array(e.ids + [eos_id], dtype=np.uint16))
        arr = np.concatenate(chunks)
        arr.tofile(dst)
        print(f"Encoded {label}: {arr.size:,} tokens -> {dst} ({time.perf_counter()-t1:.1f}s)", flush=True)

    if not train_bin.exists():
        encode_split(ds_train, train_bin, "train")
    if not val_bin.exists():
        encode_split(ds_val, val_bin, "val")

    print(f"Done! Total prep time: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
