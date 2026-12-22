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
- dual-field
- tdgl
- stiefel
- householder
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

# 🥔 Potato-35M (v2.0 & v3.1 SSB Dual-Field)

**Paper:** *On the Interaction of Tokens in a Dynamic Field*  
**Code:** [github.com/NACHN/Potato](https://github.com/NACHN/Potato)  
**License:** MIT + NO CLAUDE License ([MITNC-1.0](LICENSE)) (`LicenseRef-MITNC-1.0`)

**Potato-35M** is a family of `~34.9M`-parameter (`~26.5M` non-embedding) $O(1)$-decode-memory autoregressive language models trained end-to-end on a **single 8GB NVIDIA RTX 4060 GPU**:
* **Potato v3.1 (Latest Flagship — SSB Dual-Field, $\alpha \equiv 1$):** Combines a **TDGL Double-Well Slow Field ($\Psi$)** (spontaneously forming vacuum domain walls at real document boundaries) with a **Lossless Stiefel-Householder Fast Field ($W$, $\beta \in (0, 2)$, $\alpha \equiv 1$)** via **Non-Additive Gauge Coupling**. Breaks below `40 PPL` (`39.45 @ 2048`) on just `163.84M` tokens — beating Potato v2.0 at every context length (`-0.72` to `-1.07 PPL`), hitting **`99.9% → 95.7%`** on Zoology MQAR, **`100.0%`** 8× Causal Parity, and **`7.33 PPL`** (`@1024`) on 15.7M TinyStories!
* **Potato v2.0 (1.08B-Token Scaled Release):** Single live-weight Gated Delta-Rule operator field $\Phi_W$ scaled across `0.16B → 0.57B → 1.08B` tokens (`FineWeb-Edu + Cosmopedia + Wikipedia + Math + Python`) + 1024-length Aligned Chat SFT (`5.47` Val SFT PPL), streaming live chat at **`94.1 tok/s`** in only **`85 MB` VRAM**.

## Included Checkpoints
| File | Architecture | Pretrain Tokens | FineWeb-Edu PPL (`512 / 1024 / 2048 / 4096`) | Field Ablation (`@2048`) |
| --- | --- | ---: | ---: | --- |
| `pretrain_v31_164m.pt` | **Potato v3.1 Dual-Field (`\alpha \equiv 1`)** | `163.8M` | **`44.05 / 40.87 / 39.45 / 40.98`** | `W=0: 97.48 (+147%)` \| `Psi=0: 57.07 (+45%)` |
| `chat_v31_final.pt` | **Potato v3.1 Dual-Field Chat SFT** *(auto-included when complete)* | `163.8M` | Ready for v3.1 chat | `CKA(Psi, X) = 0.493`, `W_SV_p50 = 0.589` |
| `pretrain_v2_1b.pt` | Potato v2.0 (`Phi_W`, 1.08B scaled) | `1,081.3M` | **`31.61 / 29.48 / 28.46 / 29.80`** | `Phi_W=0: 57.27 (+101.2%)` |
| `chat_final.pt` | Potato v2.0 (1.08B + 1024-len Aligned SFT) | `1,081.3M` | SFT Val PPL **`5.47`** | Live chat: `94.1 tok/s`, `85 MB VRAM` |

## Quickstart (PyTorch, Zero Extra Frameworks)

### Load Potato v2.0 (`1.08B` Chat) with Exact $O(1)$ Streaming Decoder
```python
import torch
from tokenizers import Tokenizer
from modeling_potato import PotatoLM, IncrementalPotatoDecoder

model = PotatoLM.from_pretrained(".", ckpt_name="chat_final.pt", device="cuda", dtype=torch.bfloat16)
tok = Tokenizer.from_file("tokenizer.json")
dec = IncrementalPotatoDecoder(model, steps=4)
```

### Load Flagship Potato v3.1 (SSB Dual-Field, $\alpha \equiv 1$)
```python
import json, torch
from causal_pfd_v3_fast import CausalPFDLMv3Fast

cfg = json.load(open("config_v31.json"))
model = CausalPFDLMv3Fast(**cfg).cuda().eval()
model.load_state_dict(torch.load("pretrain_v31_164m.pt", map_location="cuda", weights_only=True))
```

## Known Limitations & Help Wanted
* **Fused Triton/CUDA Kernel:** v3.1 already achieved `2.87×` speedup (`16,272 tok/s` on RTX 4060) in PyTorch, and a fused Triton WY-Householder + Stiefel kernel can close the remaining gap to FlashAttention.
* **Sparse MoE Dynamical Core & 125M–1B Multi-GPU Scaling:** Community PRs and multi-GPU runs welcome at [github.com/NACHN/Potato](https://github.com/NACHN/Potato)!
