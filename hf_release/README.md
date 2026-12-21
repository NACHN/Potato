---
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- potato
- pfd-net
- dynamic-field
- linear-attention
- delta-rule
- recurrent-depth
- constant-memory
- custom-architecture
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/cosmopedia-100k
- wikimedia/wikipedia
- HuggingFaceTB/finemath
- microsoft/orca-math-word-problems-200k
- HuggingFaceTB/smol-smoltalk
- HuggingFaceTB/everyday-conversations-llama3.1-2k
- yahma/alpaca-cleaned
---

# 🥔 Potato-35M (Particle-Field Dual-Track Network v2.0)

**Paper:** *On the Interaction of Tokens in a Dynamic Field*  
**Code:** [github.com/NACHN/Potato](https://github.com/NACHN/Potato)  
**License:** MIT + NO CLAUDE License ([MITNC-1.0](LICENSE)) (`LicenseRef-MITNC-1.0`)

**Potato-35M** is a `34.90M`-parameter (`26.51M` non-embedding) autoregressive language model built on a novel $O(1)$-decode-memory **Particle-Field Dual-Track** architecture (`PFD-Net v2.0`), trained end-to-end up to **`1.08B` tokens** on a **single 8GB NVIDIA RTX 4060 GPU**.

## Why Potato?
* **$O(1)$ Constant Decode Memory:** Maintains a fixed-size live-weight Gated Delta-Rule operator field $\Phi_W \in \mathbb{R}^{8 \times 64 \times 64}$ + local sliding window $W=64$. Streams live chat at **`94.1 tok/s`** in only **`85 MB` VRAM** (`70.0 MB/tok` at `4k` context, vs. `136.9 MB/tok` for an equal-param Llama-TF).
* **Zero-Shot $8\times$ Context Extrapolation:** Trained exclusively at `N_train = 512`, FineWeb-Edu validation perplexity improves monotonically out to `2048` (`4×`) and stays below `30 PPL` at `4096` (`8×`)!
* **Test-Time Latent Thinking:** Shared damped SwiGLU dynamical core allows adjusting thinking steps `T` at inference time without extra parameters.

## Included Checkpoints
| File | Description | Cumulative Pretrain Tokens | FineWeb-Edu PPL (`512 / 1024 / 2048 / 4096`) |
| --- | --- | ---: | ---: |
| `pretrain_v3_1b.pt` | Base 1.08B pretrained model (`FineWeb-Edu + Cosmopedia + Wikipedia + Math + Python`) | `1,081.3M` (`1.08B`) | **`31.61 / 29.48 / 28.46 / 29.80`** (`Phi_W=0 @2k: 57.27`, `+101.2%`!) |
| `pretrain_v2_573m.pt` | Stage 2 base checkpoint (`FineWeb-Edu + Cosmopedia`) | `573.4M` | `33.13 / 30.65 / 29.65 / 30.75` (`Phi_W=0 @2k: 50.44`) |
| `chat_final.pt` | Latest Aligned Chat SFT checkpoint (auto-selected upon upload) | `1.08B` / `0.57B` | Ready for real-time streaming chat |

## Quickstart (PyTorch, Zero Extra Frameworks)

```python
import torch
from tokenizers import Tokenizer
from modeling_potato import PotatoLM, IncrementalPotatoDecoder

model = PotatoLM.from_pretrained(".", ckpt_name="chat_final.pt", device="cuda", dtype=torch.bfloat16)
tok = Tokenizer.from_file("tokenizer.json")
dec = IncrementalPotatoDecoder(model, steps=4)

id_user = tok.token_to_id("<|user|>")
id_asst = tok.token_to_id("<|assistant|>")
id_end  = tok.token_to_id("<|end|>")

prompt = [id_user] + tok.encode("Hi! Who are you?").ids + [id_end, id_asst]
for tid in prompt:
    logits = dec.step(tid)

out_ids = []
for _ in range(128):
    nxt = int(torch.argmax(logits))
    if nxt in (0, id_end):
        break
    out_ids.append(nxt)
    logits = dec.step(nxt)

print(tok.decode(out_ids, skip_special_tokens=True))
```

## Known Limitations & Help Wanted
* **35M Factual Capacity:** As a 35M model trained on a single 8GB GPU, it is a research proof-of-concept rather than a factual encyclopedia.
* **Pure PyTorch Delta-Rule Overhead:** Community Triton/CUDA fused kernels for `GatedDeltaOperatorField` are warmly welcomed!
* **Dense 16× FFN Cost:** Exploring sparse MoE inside the shared dynamical core and scaling to `125M / 350M / 1B` on A100/H100 clusters are top open directions.
