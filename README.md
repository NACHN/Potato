# 🥔 Potato v3.3: Particle-Field Intelligence — Beyond Tokens, Attention & Next-Token Prediction

[![arXiv](https://img.shields.io/badge/arXiv-2612.34778-b31b1b.svg)](https://arxiv.org/abs/2612.34778)
[![Paper](https://img.shields.io/badge/Paper-PDF%20(v3.3)-b31b1b.svg)](paper/main_v33.pdf)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(MIT%20%2B%20No%20Claude)-blue.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/Architecture-Potato%20v3.3%20Crystal%20%2B%20SSB%20Dual--Field-ef4444.svg)](#)
[![Cloud Ready](https://img.shields.io/badge/Cloud%20DDP-train__cloud.py%20(11M--700M)-0ea5e9.svg)](#cloud-multi-gpu-scaling-train_cloudpy)
[![Hardware](https://img.shields.io/badge/Proven%20on-1x%20RTX%204060%20(8GB)-76b900.svg)](#)

> **Why is it called *Potato*?** Because its $O(1)$ constant-memory dynamic field architecture is so light at inference time (`85 MB VRAM` for a 35M LLM at `94 tok/s`, and `30.5×` less memory than a KV-Cache Transformer at 8k context) that **even a potato GPU can run it**.
>
> **✨ NEW IN v3.3 — Full 4-Pillar Particle-Field Paradigm (24 Controlled Experiments on 1× RTX 4060):**
> 1. **🌌 Language Crystallization (`Crystal-Potato v1.1`)**: Drops BOTH BPE tokenization AND external linear softmax decoders — injects **Vacuum Probe Particles** (`VAC_ID = 256`) directly into the **exact same Dual-Field equations** (0 extra decoder parameters!) and reads out particles via **Boltzmann Potential-Well Energy** $E(v) = \frac{1}{2\tau}\|\hat{y} - \hat{Z}_v\|^2$. Words and clauses **nucleate non-left-to-right out of pure vacuum**!
> 2. **🔤 Zero-Tokenizer Emergent Multi-Scale Modal Decomposition & Persistent Excitation Law**: Feeds raw UTF-8 bytes (`vocab = 256`) with **zero spaces, zero compression-ratio hyperparameters, and zero boundary labels**. Eight identically-initialized TDGL slow-field modes spontaneously split into a wavelet-like hierarchy (`2.0 B` byte-start → `2.3 B` 3-byte UTF-8 `AUC = 0.984` → `5.5 B` Chinese word boundaries → `37.8 B` sentence/document walls with `128×` contrast) — governed by a quantitative **System-Identification Persistent Excitation (PE) Identifiability Law** (`Word-AUC: 0.644 → 0.820`, beating Chinese BPE on unified BPB!).
> 3. **🧠 Beyond 1-Step NTP (`Field-JEPA + Multi-Byte Decoder`, v3.2)**: Predicts future EMA macroscopic fields ($\Psi_t \to \Psi^{\text{EMA}}_{t+\Delta}$, $\Delta \in \{6, 18, 36\}$ bytes) in latent space — slashing `CKA(Psi, X)` (`0.426 → 0.233`), boosting slow-field indispensability `+33%`, and lowering BPB across all lengths with **zero inference overhead**.
> 4. **☁️ Cloud Multi-GPU Scaling Ready (`train_cloud.py`)**: 1-command `torchrun` DDP trainer (`11M` to `700M`) supporting `v31_byte`, `v32_jepa`, `crystal`, and `v31_bpe` with auto-downloading FineWeb-Edu EN/ZH datasets and spot-instance checkpoint resume!

---

## ✨ Witness "Language Crystallization" (Zero Tokenizer, Zero Separate Decoder)

Instead of generating text strictly 1 token left-to-right with an external linear classifier, **Crystal-Potato** injects a block of **Vacuum Probe Particles** directly into the Dual Field $(W, \Psi)$. The probes negotiate bidirectionally inside the block and **nucleate from lowest Boltzmann Free Energy outward** — notice in English how `a y ·` crystallizes *before* `p l` snaps backwards to form `play ·`, and in Chinese how the **3-byte UTF-8 lattice seeds (`◇ / ◆`)** form first before flashing into solid characters (`研 究`, `基 础`) right next to an already-crystallized comma `,`!

<p align="center">
  <img src="assets/language_crystallization_en.gif" width="49%" alt="English 32-Byte Language Crystallization Animation (Crystal-Potato v1.1)"/>
  <img src="assets/language_crystallization_zh.gif" width="49%" alt="Chinese 24-Byte Two-Level UTF-8 Language Crystallization Animation (Crystal-Potato v1.1)"/>
</p>

<details>
<summary><b>📸 View High-Resolution Step-by-Step Crystallization Filmstrips & Bidirectional Middle-Infilling</b></summary>

<p align="center">
  <img src="assets/language_crystallization_en_sheet.png" width="96%" alt="English 32-Byte Language Crystallization Filmstrip"/>
</p>
<p align="center">
  <img src="assets/language_crystallization_zh_sheet.png" width="96%" alt="Chinese 24-Byte Two-Level UTF-8 Language Crystallization Filmstrip"/>
</p>

* **10.8M English Crystal-Potato (`block = 32 B`, `leak = 0.00e+00`, 0 extra decoder weights):** `p=25%` vacuum: **`88%` Top-1 Byte Acc (`0.58 BPB`)** | `p=50%`: **`73%` (`1.30 BPB`)** | **Exact 11/11 Bidirectional Middle-Infilling** (impossible for left-to-right NTP):
  `Once upon a time, there was a [○○○○○○○○○○○] who loved to play.` → **`Once upon a time, there was a 【little girl】 who loved to play.`**
* **10.8M Chinese Crystal-Potato (`block = 24 B = 8 chars`, `leak = 0.00e+00`, UTF-8 coherent nucleation):** `p=25%` vacuum: **`70%` Top-1 Byte Acc (`1.57 BPB`)** | `p=50%`: **`52%` (`2.49 BPB`)** | Dual-field ablations confirm both fast field $W$ (`+0.17 BPB`) and slow field $\Psi$ (`+0.07 BPB`) drive cross-block crystallization.
* **Try it live in your terminal:** `python demo_crystallization.py --lang en` or `python demo_crystallization.py --lang zh`!

</details>

---

## Core Idea: Unified Particle-Field Physics (`v3.1` → `v3.3`)

Standard Transformers couple local syntax, long-range memory, and reasoning depth into stacked $O(N^2)$ attention layers ($O(N)$ exploding KV-cache + fixed depth ceiling + artificial BPE tokenization + myopic 1-step NTP). **Potato** derives the entire stack from many-body **Particle-Field (P3M) + Spontaneous Symmetry Breaking (SSB)** physics (strictly causal `leak = 0.0`, $O(1)$ constant decode memory):

1. **Composite Invariant $(Z, \Psi)$ — True Microscopic Particles + Multi-Mode TDGL Slow Field**:
   - **Microscopic Invariant ($Z$)**: Either BPE embeddings or **pure raw UTF-8 bytes (`vocab = 256`, zero tokenizer!)** that never get overwritten across depth.
   - **Macroscopic Multi-Mode TDGL Slow Field ($\Psi \in \mathbb{R}^{N \times d_\psi}$, $M = 4\text{–}8$ modal components)**: Evolves via multi-head chunk-parallel causal transport + pointwise double-well condensation $V(\Psi) = -\frac{\mu}{2}\|\Psi\|^2 + \frac{\lambda}{4}\|\Psi\|^4$. Identically-initialized modes spontaneously break symmetry into fast character/word modes and ultra-slow clause/document modes (`CKA(Psi, Z) = 0.092`).
2. **Lossless Stiefel-Householder Fast Field ($W \in \mathbb{R}^{H_f \times d \times d}$, $\alpha \equiv 1$)**:
   - Completely removes scalar exponential forgetting ($\alpha \equiv 1$, zero magic numbers!) while relaxing write strength to **$\beta \in (0, 2)$** via exact WY chunk-parallel Householder reflections (enabling negative eigenvalues for exact 8× Parity & group reflections) + pointwise **Stiefel Higgs condensation** $W \leftarrow W + \eta_w(W - W W^\top W)$ that holds singular values full-rank on $O(d)$ (`p50 = 0.59–0.80`, **589×** higher than decayed v3.0!).
3. **Non-Additive Gauge / Yukawa Coupling + Local Direct Force ($\mathcal{F}_{\text{PP}}$)**:
   - $\Psi$ directly modulates the fast field's write/read geometry and particle operator laws, combined with a translation-invariant sliding window ($W = 64$; bidirectional inside active Crystal-Potato probe blocks).
4. **Shared Damped SwiGLU Integrator ($\times T$ Latent Steps) + Field-JEPA / Vacuum Crystallization**:
   - Single shared dynamical core iterated $T$ steps (unlocking **0-CoT latent depth extrapolation**), trainable via standard NTP, **Field-JEPA + Multi-Byte Decoder (`v3.2`)**, or **Zero-Extra-Decoder Vacuum-Probe Crystallization (`Crystal-Potato v1.1`)**.

---

## Headline Results (All 24 Experiments Reproduced on 1× RTX 4060 8GB)

### 1. Zero-Tokenizer Emergent Multi-Scale Segmentation & Persistent Excitation Law (Exp 18–22)

Removing the tokenizer completely (`vocab = 256`, **zero `target_ratio`, zero `ratio_loss`, zero boundary labels**) reveals that **Potato's TDGL slow field spontaneously discovers linguistic boundaries from raw bytes — even on strictly zero-space Chinese (`ASCII spaces = 0`)!**

| Experiment (Zero Tokenizer, `vocab = 256`) | Context Extrapolation (Unified **BPB**, Lower is Better) | Unsupervised Boundary Discovery (0 Labels!) | Dual-Field Physics |
| --- | --- | --- | --- |
| **English TinyStories (6.0M vs 6.4M Byte-Llama)** | **Byte-Potato:** `1.030 → 1.006 → 0.996` (4×)<br>Byte-Llama 8L: `1.030 → 1.604 → 3.335` 💥 | Word/Punct AUC: **`0.9945`** (Llama `0.705`)<br>Sent/Story AUC: **`0.9995`** (Llama `0.273`) | `CKA(Psi,Z)=0.186`<br>`W_SV_mean=0.970` |
| **Zero-Space Chinese PE Law (6.0M, `0` Spaces)** | `@512/1k/2k B`: **`2.085 → 2.082 → 1.988`**<br>(`W=0: 3.040`, `Psi=0: 2.165`) | UTF-8 3-Byte AUC: **`0.9712`**<br>**PE Law (Freq `<20 → ≥500`):** Word AUC climbs **`0.644 → 0.707 → 0.734 → 0.820`** ($\rho = +0.565$ w/ $H_{\text{right}}$!) | `CKA(Psi,Z)=0.099`<br>`W_SV_mean=0.950` |
| **Zero-Space Chinese 24.0M (8 Identical Modes)** | **24M Byte-Potato (`105M B`):** **`1.611 / 1.608 / 1.593 / 1.367`** (8×)<br>*Beats 16M ZH BPE-Potato (`1.691 / 1.702 / 1.731`)!* | 8 identical modes split into `2.0B` byte-start → `2.3B` UTF-8 (`AUC=0.984`) → **`5.5B` Word Mode 6** → **`37.8B` Sent/Doc Mode 5 (`128×`!)**; Model-Ent Word AUC **`0.852`** | `CKA(Psi,Z)=0.092`<br>`W=0:+48%`, `Psi=0:+11%` |
| **24.0M Clean Chinese Edu + Pure-Byte Belle SFT** | `Fineweb-Edu-ZH` (`465M B`, `L=1024 B`):<br>**`2.156 → 1.529 BPB`** (`@2k: 1.520`, `@4k: 1.527`) | Pure `0..255` ASCII control-byte SFT (`0x01/0x02/0x03`, `1.148 BPB`) — live CLI: `python chat_zh_byte.py` | `W=0:+54.2%`<br>**`Psi=0:+17.0%`** |

<p align="center">
  <img src="assets/byte_potato_emergent_segmentation.png" width="49%" alt="English Zero-Tokenizer Emergent Segmentation 0.995 AUC"/>
  <img src="assets/zh_25m_byte_potato_showcase.png" width="49%" alt="Zero-Space Chinese 24M 8-Mode Spectrum and Hunan Knife-Edge Segmentation"/>
</p>
<p align="center">
  <img src="assets/zh_pe_identifiability_law.png" width="49%" alt="System Identification Persistent Excitation Identifiability Law"/>
  <img src="assets/v32_field_jepa_comparison.png" width="49%" alt="Field-JEPA + Multi-Byte Decoder v3.2 3-Way Controlled Ablation"/>
</p>

### 2. Beyond 1-Step NTP: `Field-JEPA + Multi-Byte Decoder` (v3.2 Controlled Ablation, Exp 23)

Identical `6.0M` pure-byte backbone (`19.66M` clean `Fineweb-Edu-ZH` bytes, **zero extra inference parameters or latency**):

| Training Objective (`6.0M`, `vocab = 256`, `leak = 0.0`) | `@512 B` | `@1024 B` | **`@2048 B`** | **`Psi=0` Penalty (`+BPB`)** | **`CKA(Psi, X)`** (Lower = More Decoupled) | Best-Mode Word AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Pure 1-Byte NTP ($b_{t+1}$) | `2.155` | `2.180` | `2.237` | `+0.074` | `0.291` | `0.503` (undifferentiated) |
| 2. MTP-Only ($b_{t+1,2,3,4,6}$) | `2.145` | `2.171` | `2.227` | `+0.070` ↓ | `0.426` (coupled ↑) | **`0.710`** |
| **3. Field-JEPA ($\Delta \in \{6,18,36\}$) + MTP Decoder** | **`2.138`** | **`2.167`** | **`2.221`** | **`+0.093` (+33% vs MTP!)** | **`0.233` (cleanest!)** | **`0.708`** |

---

### 3. 35M Real-World FineWeb-Edu: Five-Model Same-Data Showdown & 1.08B Scaling (Exp 12 & 17)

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

<p align="center">
  <img src="assets/fineweb_35m_v31_vs_all.png" width="49%" alt="35M FineWeb-Edu 5-Model Showdown (v3.1)"/>
  <img src="assets/fineweb_35m_v31_domain_walls.png" width="49%" alt="Emergent TDGL Domain Walls and Stiefel Higgs Spectrum in FineWeb-Edu"/>
</p>

---

### 4. Core Algorithmic, Extrapolation & Efficiency Benchmarks (Exp 1–16)

| Benchmark | Baselines / Previous Best | **Potato v3.1 (`\alpha \equiv 1`, Dual-Field)** |
| --- | --- | --- |
| **1D Causal Parity** (`N=32 → 256`, 8×) | Llama-4L `49.6%` \| GLA-4L `50.2%` \| Potato v2.0 `50.3%` \| v3 w/o Stiefel `50.5%` | **`100.0% / 100.0% / 100.0% / 100.0%`** (`loss=0.0000` in 500 steps!) |
| **Zoology MQAR** (gap $\ge 57 >$ RF `44`) | SWA `3.3%` \| GLA `37.0%→12.2%` \| Potato v2.0 `97.5%→93.7%` | **`99.9% / 99.0% / 97.9% / 95.7%`** (**New Record! `+83.5%` over GLA at $K=16$**) |
| **TinyStories 15.7M** (`13.1M` tok, `@256/512/1024`) | Llama `8.21/8.81/12.10` \| SWA `8.06/7.79/7.98` \| GLA `8.48/8.20/8.32` \| v2.0 `7.90/7.59/7.75` | **`8.02 / 7.86 / 7.33`** (**All-Time `@1024` Record! `-0.42 PPL` vs v2.0**, `W_SV_p50 = 0.638`, `23,308 tok/s`!) |
| **35M Pretraining Speed (RTX 4060)** | Potato v3.0 `5,662 tok/s` \| Potato v2.0 `14,506 tok/s` | **`16,272 tok/s`** (**2.87×** faster than v3.0, **+12%** faster than v2.0, `4.85 GB` peak VRAM!) |
| **iGSM 0-CoT Math Depth** (`op=1..5 → 13`) | Llama-6L `27.1%` \| SWA-6L `20.3%` \| GLA-6L `24.0%` at `op=7` | **Potato (Autonomous): `57.0%` (`op=7`), `41.7%` (`op=9`)** — $T=6\to 8\to 12$ lifts `+30%` / `+14%` w/ 0 CoT! |
| **Real RTX 4060 Decode** (`B=32, N=8192`) | KV-Cache TF: `15.41 ms`, `3,147 MB` (OOM at `16k`) | **Potato (`T=4`): `5.34 ms` (`2.9×` faster), `103 MB` (`30.5×` less VRAM, flat at `16k`!)** |
| **2D Visual Maze** ($9\times 9 \to 33\times 33$) | 8L 2D-ViT: `100% / 27.7% / 0.0%` at $17^2$ | **2D Potato: `99.8%` ($9^2$) / `98.2%` ($13^2$) / `89.5%` ($17^2$) / `78.9%` ($25^2$) / `64.1%` ($33^2$!)** |

<p align="center">
  <img src="assets/v31_alpha_comparison.png" width="49%" alt="v3.1 Alpha Ablation: MQAR, Stiefel Spectrum, TinyStories 7.33"/>
  <img src="assets/step2_igsm_curves.png" width="49%" alt="iGSM Latent Thinking Wavefront"/>
</p>

---

## Cloud Multi-GPU Scaling (`train_cloud.py`)

Clone directly onto any cloud GPU machine (`1×` to `8×` RTX 4090 / A100 / H100) and scale **Zero-Tokenizer Byte-Potato**, **Field-JEPA v3.2**, **Crystal-Potato**, or **BPE Potato v3.1** from `11M` to `700M` with one command (supports automatic `torchrun` DDP, auto-downloading clean EN/ZH FineWeb-Edu shards, `--grad-checkpoint`, and full spot-instance `--resume`):

```bash
git clone https://github.com/NACHN/Potato.git
cd Potato
pip install -r requirements.txt

# 1. Single A100 / 4090: Scale Zero-Tokenizer Chinese Byte-Potato v3.1 to 125M on ~1.1 GB clean Fineweb-Edu-ZH
python train_cloud.py --arch v31_byte --size 125m --dataset fineweb_edu_zh --shards 80 --seq-len 1024 --steps 20000

# 2. 4x A100 / H100 (DDP): Scale Crystal-Potato (Language Crystallization!) to 125M on 2 GB English FineWeb-Edu
torchrun --nproc_per_node=4 train_cloud.py --arch crystal --size 125m --block-size 32 --dataset fineweb_edu_en --target-mb 2000 --seq-len 1024 --steps 30000

# 3. 8x H100 (DDP): Scale Field-JEPA + Multi-Byte Potato v3.2 to 350M on Chinese Fineweb-Edu
torchrun --nproc_per_node=8 train_cloud.py --arch v32_jepa --size 350m --dataset fineweb_edu_zh --shards 200 --seq-len 1024 --grad-checkpoint --steps 40000

# 4. Resume seamlessly after any spot interruption:
python train_cloud.py --arch v31_byte --size 125m --dataset fineweb_edu_zh --resume runs/cloud_v31_byte_125m_fineweb_edu_zh/checkpoints/latest.pt
```

---

## Local Quickstart & Demos (1× 8GB GPU)

### 1. Live Interactive Demos
```bash
python demo_crystallization.py --lang en          # watch English sentences crystallize live in ANSI color!
python demo_crystallization.py --lang zh          # watch 2-level Chinese UTF-8 crystallization live!
python chat_zh_byte.py                            # live chat with 24M Zero-Tokenizer pure-byte Chinese Potato
python chat_pfd.py --max-tokens 512               # live O(1) streaming chat with 35M English Potato (94 tok/s, 85 MB VRAM)
```

### 2. Core Python APIs
```python
import torch
from causal_pfd_v3_fast import CausalPFDLMv3Fast   # Flagship Dual-Field (BPE or vocab=256 Zero-Tokenizer)
from potato_crystal import CrystalPotatoLM, VAC_ID  # Pure-Potato Vacuum-Probe Crystallization + Boltzmann Readout

# Zero-Tokenizer Potato v3.1 (vocab=256, alpha=1, 8 slow-field modes, leak=0.0)
byte_lm = CausalPFDLMv3Fast(
    vocab_size=256, d_inv=384, h_state=640, d_psi=96, n_psi_heads=8,
    n_heads=10, n_field_heads=8, field_dim=64, chunk_size=64, window=64,
    mlp_x_dim=8960, default_steps=4, alpha_mode="none",
).cuda()

# Crystal-Potato v1.1 (0 extra decoder weights, strict inter-block causality leak=0.0)
crystal = CrystalPotatoLM(n_real_particles=256, block_size=32, ctx_window=64).cuda()
```

### 3. Reproduce Key Benchmarks
```bash
python showcase_language_crystallization.py       # Train 10.8M EN + ZH Crystal-Potato & render animated GIFs (~80 min)
python exp_v32_field_jepa.py                      # Field-JEPA + Multi-Byte Decoder 3-way ablation (~34 min)
python exp_v31_zh_identifiability.py              # Zero-Space Chinese Persistent Excitation Identifiability Law (~13 min)
python exp_v31_byte_zero_tokenizer.py             # Zero-Tokenizer English Byte-Potato (0.995 AUC) vs Byte-Llama (~16 min)
python exp_v31_alpha_and_speed.py                 # v3.1 3-route alpha ablation: MQAR 95.7% + TS 7.33 (~45 min)
python train_v31_35m_fineweb.py                   # 35M FineWeb-Edu v3.1 (39.45 PPL @ 2048, ~3.8h)
python exp_v3_phase2_dual_field.py                # 8x Causal Parity (100%) + Regime Domain Walls (~35 min)
python exp_step2_igsm.py                          # iGSM 0-CoT Latent Thinking Wavefront (~19 min)
python bench_decode_throughput.py                 # Real GPU Decode Throughput & VRAM (~3 min)
```

---

## Paper & Documentation

* **ArXiv Preprint**: [*On the Interaction of Tokens in a Dynamic Field* (v3.3 PDF)](paper/main_v33.pdf) (LaTeX source in [`paper/main.tex`](paper/main.tex))
* **v3.0 × CHAOS Theoretical Blueprint (Chinese)**: [`Potato+CHAOS.md`](Potato+CHAOS.md)
* **Full Chronological Research Log (Chinese, 24 Experiments)**: [`ARCHITECTURE_AND_EXPERIMENTS.md`](ARCHITECTURE_AND_EXPERIMENTS.md)
* **Hugging Face Model Card & Uploader**: [`hf_release/`](hf_release/)

---

## Known Limitations & Help Wanted

> *Every mechanism in this repo — Dual-Field ($\alpha \equiv 1$), Zero-Tokenizer Multi-Scale Modal Decomposition, Field-JEPA, and Language Crystallization — has been verified end-to-end on a single 8GB RTX 4060. Now it's ready for community kernels and cloud-scale GPUs!*

| Area | Current Bottleneck / Limitation | How You Can Help (PRs & Experiments Welcome!) |
| --- | --- | --- |
| **1. Fused Triton / CUDA WY-Householder Kernel** | Pure PyTorch `C=64` WY + TF32 batching already achieves `16,272 tok/s` (`2.87×` over v3.0), but the chunk scan and `C×C` solve still run in Eager PyTorch. | Fuse lossless Householder-Delta WY ($\beta \in (0,2), \alpha \equiv 1$) + Stiefel condensation into a single Triton/CUDA kernel to match FlashAttention throughput! |
| **2. Cloud Scaling (`125M–1B+` × `10B–100B` Bytes/Tokens)** | All 24 experiments were run on 1× 8GB RTX 4060 (`6M–35M` params, `20M–1.08B` units). Fact memorization and clean long-form crystallization need larger data & weights. | Run `train_cloud.py` on A100/H100 clusters (`125m` / `350m` / `700m`) on FineWeb-Edu, `enwik8`, or `SIGHAN PKU/MSR` and share scaling curves! |
| **3. Unified `Crystal-Potato + Field-JEPA` + Sparse MoE Core** | `Field-JEPA` (`exp_v32_field_jepa.py`) and `Crystal-Potato` (`potato_crystal.py`) are currently separate modules, and the shared SwiGLU core is dense. | Combine Field-JEPA on the clean history stream directly with Crystal-Potato probe blocks, and explore Top-$k$ sparse MoE inside the shared dynamical step! |
| **4. Exact $O(1)$ Incremental Streaming CLI for v3.1 & Crystal-Potato** | `chat_pfd.py` ships exact $O(1)$ incremental decode for v2.0; `chat_zh_byte.py` and `demo_crystallization.py` currently replay the active window. | Port exact $O(1)$ stateful `(W, Psi)` incremental caching to `CausalPFDLMv3Fast` and `CrystalPotatoLM` for blazing-fast infinite-context streaming! |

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
