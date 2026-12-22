# 🥔 Potato v3.1: On the Interaction of Tokens in a Dynamic Field

[![Paper](https://img.shields.io/badge/Paper-PDF%20(v3.1)-b31b1b.svg)](paper/main_v31.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/Architecture-Potato%20v3.1%20SSB%20Dual--Field-ef4444.svg)](#)
[![Hardware](https://img.shields.io/badge/Trained%20on-1x%20RTX%204060%20(8GB)-76b900.svg)](#)

> **Why is it called *Potato*?** Because its $O(1)$ constant-memory dynamic field architecture is so light at inference time (`85 MB VRAM` for a 35M LLM at `94 tok/s`, and `30.5×` less memory than a KV-Cache Transformer at 8k context) that **even a potato GPU can run it**.
>
> **🔥 NEW — Potato v3.1 (Spontaneously Symmetry-Broken Dual-Field Architecture):** Upgrades Potato from a single linear memory field (`v2.0`) to a **coupled two-field dynamical system**: a **TDGL Double-Well Slow Field ($\Psi$)** that spontaneously forms vacuum domain walls at real document/topic boundaries + a **Lossless Stiefel-Householder Fast Field ($W$, $\beta \in (0, 2)$, $\alpha \equiv 1$ — zero scalar decay, zero magic numbers!)** with **Non-Additive Gauge Coupling** and a **2.87× faster exact WY chunk-parallel kernel** (`16,272 tok/s` on 35M, faster than v2.0!).

---

## Core Idea: From Single Field (`v2.0`) to SSB Dual-Field (`v3.1`)

Standard Transformers couple local syntax, long-range memory, and reasoning depth into stacked $O(N^2)$ attention layers ($O(N)$ exploding KV-cache + fixed depth ceiling). **Potato** re-derives sequence modeling from many-body **Particle-Field (P3M) + Spontaneous Symmetry Breaking (SSB)** physics via a 4-stage GPU-parallel Operator Splitting scheme (strictly causal `leak = 0.0`, $O(1)$ constant decode memory):

1. **Composite Invariant $(Z, \Psi)$ — Static Identity + Emergent Dynamic Vacuum**:
   - **Microscopic Invariant ($Z$)**: Normalized token embeddings that never get overwritten across depth.
   - **Macroscopic TDGL Slow Field ($\Psi \in \mathbb{R}^{N \times d_\psi}$)**: Evolves via multi-head chunk-parallel causal transport + pointwise double-well condensation $V(\Psi) = -\frac{\mu}{2}\|\Psi\|^2 + \frac{\lambda}{4}\|\Psi\|^4$. Locks macroscopic context vacua with zero decay when $\mu > 0$, and **spontaneously melts vacua into sharp Domain Walls** at document, narrative, or rule switches (`CKA(Psi, X) = 0.071–0.493`, strictly decoupled from LM readout).
2. **Lossless Stiefel-Householder Fast Field ($W \in \mathbb{R}^{H_f \times d \times d}$, $\alpha \equiv 1$)**:
   - Completely removes scalar exponential forgetting ($\alpha \equiv 1$, zero magic numbers!) while relaxing write strength to **$\beta \in (0, 2)$** via exact WY chunk-parallel Householder reflections (enabling negative eigenvalues for exact 8× Parity & group reflections) + pointwise **Stiefel Higgs condensation** $W \leftarrow W + \eta_w(W - W W^\top W)$ that keeps singular values full-rank on the orthogonal manifold $O(d)$ (`p50 = 0.59–0.64`, **457×** higher than decayed v3.0!).
3. **Non-Additive Gauge / Yukawa Coupling + Local Direct Force ($\mathcal{F}_{\text{PP}}$)**:
   - $\Psi$ directly modulates the fast field's write/read geometry and the particle kernel's effective laws (rather than naive residual addition), combined with a translation-invariant causal sliding window ($W = 64$).
4. **Shared Damped SwiGLU Integrator ($\times T$ Latent Steps)**:
   - A single shared dynamical core evolves token states $X^{(t)} \to X^{(t+1)}$ over $T$ steps — unlocking **test-time latent thinking depth extrapolation with 0 CoT tokens**.

---

## Headline Results (All Reproduced on 1× RTX 4060 8GB)

### 1. 35M Real-World FineWeb-Edu: Five-Model Same-Data Showdown & 1.08B Scaling

All five architectures in the top block are strictly causal (`leak = 0.0`), parameter-matched (`~34.9M` total / `~26.5M` non-embedding), trained on the **exact same `163.84M` tokens** (`N_train = 512`), and evaluated zero-shot up to **`8×` context (`N = 4096`)**:

| Model (`~34.9M`, `N_train = 512`) | Tokens | **`@512` (1×)** | **`@1024` (2×)** | **`@2048` (4×)** | **`@4096` (8×)** | **`W=0` (@2k)** | **`Psi=0` (@2k)** | **`@4k` BW** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-TF 8L (Global RoPE) | `0.16B` | **`42.78`** | `73.34` 💥 | `134.17` 💥 | `197.05` 💥 | — | — | `136.9 MB` |
| SWA-TF 8L (Window `W=64`) | `0.16B` | `47.39` | `44.18` | `43.88` | `45.18` | — | — | `70.8 MB` |
| Potato v2.0 (`T=4`, Single $\Phi_W$) | `0.16B` | `45.12` | `41.59` | `40.32` | `41.87` | `56.65 (+40.5%)` | — | **`70.0 MB`** |
| Potato v3.0 Legacy (`bias=3.2`) | `0.16B` | `46.33` | `42.90` | `41.84` | `43.43` | `127.55 (+205%)` | `62.08 (+48.4%)` | `70.8 MB` |
| **Potato v3.1 (`\alpha \equiv 1`, Dual-Field)** | **`0.16B`** | **`44.05`** | **`40.87` (#1!)** | **`39.45` (Sub-40!)** | **`40.98` (#1!)** | **`97.48 (+147%!)`** | **`57.07 (+44.6%!)`** | **`70.6 MB`** |
| *Potato v2.0 (Stage 2 HQ Scaling)* | `0.57B` | `33.13` | `30.65` | `29.65` | `30.75` | `50.44 (+70.1%)` | — | `70.0 MB` |
| ***Potato v2.0 (Stage 3, 1.08B Scaling)*** | **`1.08B`** | **`31.61`** | **`29.48`** | **`28.46`** | **`29.80`** | **`57.27 (+101.2%!)`** | *(1024-SFT: `5.47 PPL`)* | `70.0 MB` |

* **Potato v3.1 beats v2.0 at EVERY length (`-1.07 / -0.72 / -0.87 / -0.89 PPL`)** with fewer parameters (`34.84M` vs `34.90M`), breaking **below 40 PPL (`39.45`)** on just `164M` tokens and cutting the in-distribution `@512` gap to 8L global Llama-TF nearly in half (`1.27 PPL`)!
* **Both fields are independently essential on real English**: zeroing fast field $W$ hurts `@2048` by **`+147.1%`**, zeroing slow field $\Psi$ hurts `@2048` by **`+44.6%`**, `CKA(Psi, X) = 0.493`, Stiefel singular values stay full-rank (`mean = 0.846, p50 = 0.589`), and $\Psi$ spontaneously forms sharp vacuum-melting **Domain Walls** at real `<|eos|>` document boundaries!

<p align="center">
  <img src="assets/fineweb_35m_v31_vs_all.png" width="49%" alt="35M FineWeb-Edu 5-Model Showdown (v3.1)"/>
  <img src="assets/fineweb_35m_v31_domain_walls.png" width="49%" alt="Emergent TDGL Domain Walls and Stiefel Higgs Spectrum in FineWeb-Edu"/>
</p>

---

### 2. Why Removing Scalar Decay ($\alpha \equiv 1$) Unlocks Everything: MQAR, TinyStories 15.7M & 8× Parity

Controlled 3-route $\alpha$ ablation (`none` $\alpha \equiv 1$ vs. `multiscale` geometric timescales vs. `fixed_5.8`) + Phase 2A Causal Parity (`N_train = 32 → 256`, 8× OOD):

| Benchmark | Previous Best / Baselines | **Potato v3.1 (`\alpha \equiv 1`, Dual-Field)** |
| --- | --- | --- |
| **1D Causal Parity** (`N=32 → 256`, 8×) | Llama-4L `49.6%` \| GLA-4L `50.2%` \| Potato v2.0 `50.3%` \| v3 w/o Stiefel `50.5%` | **`100.0% / 100.0% / 100.0% / 100.0%`** (`loss=0.0000` in 500 steps!) |
| **Zoology MQAR** (gap $\ge 57 >$ RF `44`) | SWA `3.3%` \| GLA `37.0%→12.2%` \| Potato v2.0 `97.5%→93.7%` | **`99.9% / 99.0% / 97.9% / 95.7%`** (**New Record! `+83.5%` over GLA at $K=16$**) |
| **TinyStories 15.7M** (`13.1M` tok, `@256/512/1024`) | Llama `8.21/8.81/12.10` \| SWA `8.06/7.79/7.98` \| GLA `8.48/8.20/8.32` \| v2.0 `7.90/7.59/7.75` | **`8.02 / 7.86 / 7.33`** (**All-Time `@1024` Record! `-0.42 PPL` vs v2.0**, `W_SV_p50 = 0.638`, `23,308 tok/s`!) |
| **35M Pretraining Speed (RTX 4060)** | Potato v3.0 `5,662 tok/s` \| Potato v2.0 `14,506 tok/s` | **`16,272 tok/s`** (**2.87×** faster than v3.0, **+12%** faster than v2.0, `4.85 GB` peak VRAM!) |

<p align="center">
  <img src="assets/v31_alpha_comparison.png" width="54%" alt="v3.1 Alpha Ablation: MQAR, Stiefel Spectrum, TinyStories 7.33"/>
  <img src="assets/fig1_parity_and_stiefel_spectrum.png" width="44%" alt="8x Causal Parity 100% via Stiefel-Householder"/>
</p>

---

### 3. Zero-CoT Latent Thinking (iGSM), Real RTX 4060 Decode Efficiency & Cross-Domain Generality

| Benchmark | Key Comparison (Equal Parameters) | Potato Result |
| --- | --- | --- |
| **iGSM 0-CoT Math Depth** (`op=1..5 → 13`) | Llama-6L `27.1%` \| SWA-6L `20.3%` \| GLA-6L `24.0%` at `op=7` (all hit 6L wall) | **Potato (Autonomous): `57.0%` (`op=7`), `41.7%` (`op=9`)** — stepping $T=6\to 8\to 12$ lifts `+30%` / `+14%` with 0 CoT! |
| **Real RTX 4060 Decode** (`B=32, N=8192`) | KV-Cache TF: `15.41 ms`, `3,147 MB` (OOM at `16k`) | **Potato (`T=4`): `5.34 ms` (`2.9×` faster), `103 MB` (`30.5×` less VRAM, flat at `16k`!)** |
| **$A_5$ / $S_5$ Group Composition** (4× len) | Baseline TF `9.99%` / `15.87%` \| Looped TF `30.49%` | **Potato: `97.00%` ($A_5$) / `97.33%` ($S_5$ w/ structured $Z$)** |
| **Stage 1B Global Reversal** (3× len) | Bidir TF `94.5% / 4.1% / 2.4%` \| Looped TF `100% / 6.7% / 4.1%` | **Potato: `99.8% / 95.4% / 82.9%`** (`Phi=0`: `-79.9%`!) |
| **2D Visual Maze** ($9\times 9 \to 33\times 33$) | 8L 2D-ViT: `100% / 27.7% / 0.0%` at $17^2$ | **2D Potato: `99.8%` ($9^2$) / `98.2%` ($13^2$) / `89.5%` ($17^2$) / `78.9%` ($25^2$) / `64.1%` ($33^2$, 13.4× pixels!)** |

<p align="center">
  <img src="assets/step2_igsm_curves.png" width="49%" alt="iGSM Latent Thinking Wavefront"/>
  <img src="assets/decode_throughput_vram.png" width="49%" alt="RTX 4060 Real Decode Throughput and VRAM"/>
</p>

---

## Quickstart: Run or Train Your Own Potato

```bash
pip install -r requirements.txt
```

### 1. Use Flagship **Potato v3.1** (SSB Dual-Field, $\alpha \equiv 1$, Exact WY Chunk-Parallel)
```python
import torch
from causal_pfd_v3_fast import CausalPFDLMv3Fast

model = CausalPFDLMv3Fast(
    vocab_size=16384, d_inv=512, h_state=640, d_psi=96, n_psi_heads=4,
    n_heads=10, n_field_heads=8, field_dim=64, chunk_size=64, window=64,
    mlp_x_dim=9856, default_steps=4, alpha_mode="none",
).cuda()

tokens = torch.randint(0, 16384, (2, 256), device="cuda")
out = model(tokens, steps=4)  # logits: [2, 256, 16384], leak = 0.0!
```

### 2. Or Use Single-File `PotatoLM` (`v2.0`) + Exact $O(1)$ Streaming Decoder
```python
from modeling_potato import PotatoConfig, PotatoLM, IncrementalPotatoDecoder

model = PotatoLM(PotatoConfig(vocab_size=16384, d_inv=512, h_state=640, default_steps=4)).cuda().eval()
dec = IncrementalPotatoDecoder(model, steps=4)  # exact O(1) decode (2.98e-7 max diff)
next_logits = dec.step(42)
```

### 3. Chat & Reproduce Key Benchmarks on a Single 8GB GPU
```bash
python chat_pfd.py --max-tokens 512                      # live O(1) streaming chat (94 tok/s, 85 MB VRAM)
python exp_v3_phase2_dual_field.py                       # 8x Causal Parity (100%) + Regime Domain Walls (~35 min)
python exp_v31_alpha_and_speed.py                        # v3.1 3-route alpha ablation: MQAR 95.7% + TS 7.33 (~45 min)
python train_v31_35m_fineweb.py                          # 35M FineWeb-Edu v3.1 (39.45 PPL @ 2048, ~3.8h)
python exp_step2_igsm.py                                 # iGSM 0-CoT Latent Thinking Wavefront (~19 min)
python bench_decode_throughput.py                        # Real GPU Decode Throughput & VRAM (~3 min)
```

---

## Paper & Documentation

* **ArXiv Preprint**: [*On the Interaction of Tokens in a Dynamic Field*](paper/main_v31.pdf) (LaTeX source in [`paper/main.tex`](paper/main.tex))
* **v3.0 × CHAOS Theoretical Blueprint (Chinese)**: [`Potato+CHAOS.md`](Potato+CHAOS.md)
* **Full Chronological Research Log (Chinese, 17 Experiments)**: [`ARCHITECTURE_AND_EXPERIMENTS.md`](ARCHITECTURE_AND_EXPERIMENTS.md)
* **Hugging Face Model Card & Uploader**: [`hf_release/`](hf_release/)

---

## Known Limitations & Help Wanted

> *I explored this path as far as a single 8GB RTX 4060 could carry it — from v1.0 all the way to v3.1 Dual-Field (`16,272 tok/s`, `39.45 PPL` @ 164M, `28.46 PPL` @ 1.08B). Now I'm opening everything up so the community can push the kernels and scale much further together.*

| Area | Current Bottleneck / Limitation | How You Can Help (PRs & Experiments Welcome!) |
| --- | --- | --- |
| **1. Fused Triton / CUDA WY-Householder Kernel** | Although v3.1 already sped up v3.0 by **`2.87×`** (`16,272 tok/s`) via pure PyTorch `C=64` WY + Tensor Core batching, the chunk scan and `C×C` triangular solve still run in Eager PyTorch. | **Calling Triton / CUDA wizards!** Fuse the lossless Householder-Delta WY recurrence ($\beta \in (0,2), \alpha \equiv 1$) + pointwise Stiefel condensation into a single Triton/CUDA kernel to match FlashAttention training throughput. |
| **2. Dense Wide FFN Training FLOPs (`3.2×` Wall-Clock vs. Llama-TF)** | Concentrating capacity into a single wide dense SwiGLU kernel (`mlp_x_dim = 9856–10240`) iterated $T=4$ times makes training ~`3×` slower than an 8-layer Llama-TF at equal parameters. | **Explore a fine-grained sparse MoE dynamical core!** Replacing the dense `16×` FFN with Top-$k$ routed sparse experts inside the shared dynamical step can match Iso-FLOPs training speed while preserving or expanding knowledge capacity. |
| **3. Large-Scale Verification (`8GB VRAM` Ceiling)** | All 17 experiments were run on a single 8GB RTX 4060 (up to `35M` params / `1.08B` tokens). Standard zero-shot leaderboards (`LAMBADA`, `HellaSwag`, `ARC`, `PIQA`, `RULER`, `BABILong`) need `125M–1B+` scale. | **Have access to A100/H100 GPUs?** Help benchmark **Potato v3.1** at **125M / 350M / 1B** parameters on `FineWeb-Edu` (`10B–100B` tokens) against Llama-3, Mamba-2, and Gated DeltaNet! |
| **4. Pure Attention-Free Field & $O(1)$ v3.1 Streaming CLI** | Track 2 still keeps a lightweight `W=64` causal sliding window, and `chat_pfd.py` currently ships an $O(1)$ incremental decoder for v2.0. | Port the exact $O(1)$ incremental decoder to `CausalPFDLMv3Fast` (`chat_pfd.py --v31`) and explore pure attention-free multigrid upwind flux replacements for Track 2. |

---

## Citation

If you build on Potato or find this work useful, please cite:

```bibtex
@misc{dai2026interactiontokensdynamicfield,
      title={On the Interaction of Tokens in a Dynamic Field}, 
      author={Yuntao Dai},
      year={2026},
      eprint={2612.34778},
      archivePrefix={arXiv},
      primaryClass={eess.SY},
      url={https://arxiv.org/abs/2612.34778}, 
}
```

## License

Released under the **MIT + NO CLAUDE License ([MITNC-1.0](LICENSE))** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT terms for the open community, explicitly excluding Anthropic, PBC and its affiliates/models.
