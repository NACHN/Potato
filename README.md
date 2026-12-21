# 🥔 Potato: On the Interaction of Tokens in a Dynamic Field

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Trained%20on-1x%20RTX%204060%20(8GB)-76b900.svg)](#)

> **Why is it called *Potato*?** Because its $O(1)$ constant-memory dynamic field architecture is so light at inference time (`85 MB VRAM` for a 35M LLM at `94 tok/s`, and `30.5x` less memory than a KV-Cache Transformer at 8k context) that **even a potato GPU can run it**.
>
> Built from first principles by **one researcher, one AI collaborator, and a single 8GB NVIDIA RTX 4060** — open-sourced immediately so the community can test, break, optimize, and scale it together.

---

## Core Idea in One Paragraph

Standard Transformer attention treats every token as pairwise-interacting across the entire sequence ($O(N^2)$ compute, $O(N)$ exploding KV-cache) and stacks $L$ fixed distinct layers (a hard ceiling on reasoning depth). **Potato** (*Particle-Field Dual-Track Network*, `PFD-Net v2.0`) re-derives sequence modeling from many-body **Particle-Particle / Particle-Mesh (P3M)** physics:

1. **Constant Background Invariant ($Z$)**: Input token embeddings form a static anchoring potential landscape that is never overwritten, preventing representation drift across arbitrary depth.
2. **Track 1 — Live-Weight Operator Potential Field ($\Phi_W \in \mathbb{R}^{H_f \times d_k \times d_v}$)**: Long-range context is maintained as an online-updated **chunk-parallel Gated Delta-Rule linear operator** — strictly causal (`leak = 0.0`), $O(N)$ during training, and **$O(1)$ constant memory** at decode time.
3. **Track 2 — Local Direct Force ($\mathcal{F}_{\text{PP}}$)**: A translation-invariant causal sliding window ($W$) resolves sharp local syntax and fine-grained short-range interactions.
4. **Shared Autonomous / Step-Adaptive Damped Integrator**: A single shared SwiGLU dynamical core evolves token states $X^{(t)} \to X^{(t+1)}$ over $T$ latent relaxation steps, enabling **test-time latent thinking depth extrapolation** without emitting extra Chain-of-Thought tokens.

---

## Headline Results (All Reproduced on 1× RTX 4060 8GB)

### 1. Real-World 35M Language Modeling on FineWeb-Edu (Same-Data Comparison & 1.08B Scaling)

All three architectures below are strictly causal (`leak = 0.0`), parameter-matched (`~34.9M` total / `~26.5M` non-embedding), trained on the **exact same `163.84M` tokens** (`N_train = 512`), and evaluated zero-shot up to **`8×` context (`N = 4096`)**:

| Model (`~34.9M`, `N_train = 512`) | Tokens | **`@512` (1×)** | **`@1024` (2×)** | **`@2048` (4×)** | **`@4096` (8×)** | **`Phi_W = 0` (@2k)** | **`@4k` Bandwidth** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-TF 8L (Global RoPE) | `0.16B` | **`42.78`** | `73.34` 💥 | `134.17` 💥 | `197.05` 💥 | — | `136.9 MB/tok` |
| SWA-TF 8L (Window `W=64`) | `0.16B` | `47.39` | `44.18` | `43.88` | `45.18` | — | `70.8 MB/tok` |
| **Potato-35M (`T=4, Phi_W`)** | `0.16B` | `45.12` | **`41.59`** | **`40.32`** | **`41.87`** | `56.65` (`+40.5%`) | **`70.0 MB/tok`** |
| **Potato-35M (Stage 2 HQ)** | `0.57B` | `33.13` | `30.65` | `29.65` | `30.75` | `50.44` (`+70.1%`) | **`70.0 MB/tok`** |
| **Potato-35M (Stage 3 +Wiki/Math/Code)** | **`1.08B`** | **`31.61`** | **`29.48`** | **`28.46`** | **`29.80`** | **`57.27` (`+101.2%`!)** | **`70.0 MB/tok`** |

* **Beats 8-layer `SWA-TF` at every length** (`-2.27` to `-3.56 PPL`), proving long-range extrapolation comes from the live-weight operator field $\Phi_W$, not just the local window.
* **Beats `Llama-TF`'s own best 1× PPL (`42.78`)** at `2×`, `4×`, and `8×` OOD context with **half the decode bandwidth**.
* **Super-Scaling Field Utilization**: As Potato-35M scales from `0.16B → 0.57B → 1.08B` tokens, disabling $\Phi_W$ degrades `@2048` PPL by **`+40.5% → +70.1% → +101.2%`** (more than doubling perplexity!).

<p align="center">
  <img src="assets/fineweb_35m_comparison.png" width="49%" alt="35M FineWeb-Edu Same-Data Comparison"/>
  <img src="assets/scaling_1b_curves.png" width="49%" alt="Potato-35M 1.08B Scaling Law"/>
</p>

---

### 2. Zero-CoT Latent Thinking Depth Extrapolation (iGSM Natural-Language Math)

Four strictly causal, equal-parameter (`~1.91M`) families trained **only on shallow depth `op ∈ [1..5]`** (non-linear conditional rules + 2-variable DAGs, **0 Chain-of-Thought tokens**), evaluated out-of-distribution up to **`op = 13`**:

| Model (`~1.91M`, `0 CoT`, random `14.3%`) | `op=1` | `op=3` | **`op=5` (1×)** | **`op=7` (1.4×)** | **`op=9` (1.8×)** | **`op=11` (2.2×)** | **`op=13` (2.6×)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-TF 6L (Global RoPE) | `100.0%` | `90.6%` | `69.8%` | `27.1%` 💥 | `17.7%` | `22.1%` | `20.6%` |
| SWA-TF 6L (Window `W=32`) | `100.0%` | `90.9%` | `64.6%` | `20.3%` 💥 | `20.8%` | `17.2%` | `18.0%` |
| GLA 6L ($O(1)$ Linear Attn) | `100.0%` | `90.1%` | `65.4%` | `24.0%` 💥 | `22.1%` | `17.7%` | `19.3%` |
| **Potato (Autonomous, Test-Time $T$)** | **`100.0%`** | **`92.7%`** | **`72.1%`** | **`57.0%` (+30%)** | **`41.7%` (+24%)** | **`28.6%`** | **`22.4%`** |

With **zero extra parameters and zero extra output tokens**, increasing Potato's latent steps `T` propagates a causal reasoning wavefront: at `T=6`, `op=7` hits the same 6-layer wall (`26.3%`); stepping `T=6 → 8` jumps `op=7` to **`56.2%` (+29.9%)**; stepping `T=8 → 12` jumps `op=9` to **`41.7%` (+13.6%)**!

<p align="center">
  <img src="assets/step2_igsm_curves.png" width="49%" alt="iGSM Latent Thinking Wavefront"/>
  <img src="assets/mqar_operator_field.png" width="49%" alt="Zoology MQAR Operator Field Breakthrough"/>
</p>

---

### 3. Exact Associative Recall (MQAR), TinyStories 15.7M, Decode Speed & Non-Language Generality

| Benchmark | Key Comparison (Equal Parameters) | Potato Result |
| --- | --- | --- |
| **Zoology MQAR** (gap $\ge 57 >$ RF `44`) | SWA-TF `2.8–3.6%` \| GLA `37.0% → 12.2%` \| Vector $\Phi$ `25.7% → 10.3%` | **Potato $\Phi_W$ (`895K`): `97.5% → 93.7%`** (`Phi=0` crashes to `3.0%`!) |
| **TinyStories 15.7M** (`13.1M` tok) | Llama `8.21/8.81/12.10` \| SWA `8.06/7.79/7.98` \| GLA `8.48/8.20/8.32` | **Potato (`T=4`): `7.90 / 7.59 / 7.75`** (**#1 at every length**, `31.5 MB/tok`) |
| **Real RTX 4060 Decode** (`B=32, N=8192`) | KV-Cache TF: `15.41 ms`, `3,147 MB` (OOM at `16k`) | **Potato (`T=4`): `5.34 ms` (`2.9×` faster), `103 MB` (`30.5×` less VRAM, flat at `16k`!)** |
| **$A_5$ / $S_5$ Group Composition** (4× len) | Baseline TF `9.99%` / `15.87%` \| Looped TF `30.49%` | **Potato: `97.00%` ($A_5$) / `97.33%` ($S_5$ w/ structured $Z$)** |
| **Stage 1B Global Reversal** (3× len) | Bidir TF `94.5% / 4.1% / 2.4%` \| Looped TF `100% / 6.7% / 4.1%` | **Potato: `99.8% / 95.4% / 82.9%`** (`Phi=0`: `-79.9%`!) |
| **2D Visual Maze** ($9\times 9 \to 17\times 17$) | 8L 2D-ViT: `100% / 27.7% / 0.0%` exact solve | **2D Potato: `99.8% / 98.2% / 89.5%` (peak @ `T=48`)** |

<p align="center">
  <img src="assets/decode_throughput_vram.png" width="49%" alt="RTX 4060 Real Decode Throughput and VRAM"/>
  <img src="assets/maze_2d_comparison.png" width="49%" alt="2D Visual Maze Generalization"/>
</p>

---

## Quickstart: Run or Train Your Own Potato

```bash
pip install -r requirements.txt
```

### 1. Use the Clean Single-File `PotatoLM` + Exact $O(1)$ Streaming Decoder
```python
import torch
from modeling_potato import PotatoConfig, PotatoLM, IncrementalPotatoDecoder

cfg = PotatoConfig(vocab_size=16384, d_inv=512, h_state=640, default_steps=4)
model = PotatoLM(cfg).cuda().eval()

# Parallel training / prefill forward
tokens = torch.randint(0, 16384, (2, 128), device="cuda")
out = model(tokens, steps=4)  # logits: [2, 128, 16384]

# Exact O(1)-memory single-token decode (2.38e-7 max diff vs. full forward)
dec = IncrementalPotatoDecoder(model, steps=4)
next_logits = dec.step(int(tokens[0, 0]))
```

### 2. Chat with Potato-35M in Real Time (`94 tok/s`, `85 MB VRAM`)
```bash
python chat_pfd.py --self-test          # verify O(1) incremental equivalence
python chat_pfd.py --max-tokens 512     # live streaming chat (/steps <T>, /temp <v>, /reset)
```

### 3. Reproduce Key Benchmarks on a Single 8GB GPU
```bash
python exp_v2_mqar.py                                         # Zoology MQAR (~5 min)
python exp_step2_igsm.py                                      # iGSM 0-CoT Latent Thinking (~19 min)
python exp_2d_maze_pfd.py                                     # 2D Visual Maze Planning (~15 min)
python bench_decode_throughput.py                             # Real GPU Decode Throughput & VRAM (~3 min)
python prepare_tinystories.py && python exp_v2_tinystories.py # TinyStories 15.7M (~10 min)
python train_small_llm_baselines.py --models llama_35m swa_35m # 35M FineWeb-Edu Baselines
```

---

## Paper & Documentation

* **ArXiv Preprint**: [*On the Interaction of Tokens in a Dynamic Field*](paper/main.pdf) (LaTeX source in [`paper/main.tex`](paper/main.tex))
* **Full Chronological Research Log (Chinese, 13 Experiments)**: [`ARCHITECTURE_AND_EXPERIMENTS.md`](ARCHITECTURE_AND_EXPERIMENTS.md)
* **Hugging Face Model Card & Uploader**: [`hf_release/`](hf_release/)

---

## Known Limitations & Help Wanted

> *I explored this path as far as a single 8GB RTX 4060 could carry it. Now I'm opening everything up so the community can push the kernels and scale much further together.*

| Area | Current Bottleneck / Limitation | How You Can Help (PRs & Experiments Welcome!) |
| --- | --- | --- |
| **1. Kernel Speed (Eager PyTorch Delta-Rule)** | `GatedDeltaOperatorField` currently runs the chunk-wise Delta-Rule recurrence in pure Eager PyTorch, creating heavy kernel-launch overhead during training. | **Calling Triton / CUDA wizards!** Write a fused chunk-parallel Triton/CUDA kernel for the Gated Delta-Rule operator field (similar to `flash-linear-attention`) to close the training wall-clock gap with FlashAttention. |
| **2. Training FLOPs (`3.25×` Wall-Clock vs. Llama-TF)** | Concentrating all non-embedding capacity into a single `16×`-wide dense SwiGLU kernel (`mlp_x_dim = 10240`) iterated $T=4$ times makes training ~`3.25×` slower than an 8-layer Llama-TF at equal parameters. | **Explore a fine-grained sparse MoE dynamical core!** Replacing the dense `16×` FFN with Top-$k$ routed sparse experts inside the shared dynamical step can match Iso-FLOPs training speed while preserving (or increasing) knowledge capacity. |
| **3. Large-Scale Verification (`8GB VRAM` Ceiling)** | All experiments so far were conducted on a single 8GB RTX 4060 (up to `35M` params / `1.08B` tokens). Standard zero-shot LLM leaderboards (`LAMBADA`, `HellaSwag`, `ARC`, `RULER/BABILong`) require `125M–1B+` scale. | **Have access to A100/H100 GPUs?** Help benchmark Potato at **125M / 350M / 1B** parameters on `FineWeb-Edu` (`10B–100B` tokens) against Llama-3, Mamba-2, and Gated DeltaNet! |
| **4. 2-Stage / Hybrid Step-Specialized Cores** | Using 1 strictly shared core sacrifices `~2.3 PPL` inside `N=512` compared to 8 distinct global layers (though Potato wins on `N >= 1024`). | Test **2–3 grouped dynamical cores** (e.g., shallow perception + deep recurrent reasoning) or adaptive halting (ACT) so easy tokens exit at `T=2` and hard reasoning tokens relax to `T=8+`. |

---

## Citation

If you build on Potato or find this work useful, please cite:

```bibtex
@article{dai2026potato,
  title   = {On the Interaction of Tokens in a Dynamic Field},
  author  = {Dai, Yuntao},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the **MIT + NO CLAUDE License ([MITNC-1.0](LICENSE))** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT terms for the open community, explicitly excluding Anthropic, PBC and its affiliates/models.
