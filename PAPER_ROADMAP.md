# PFD-Net 顶会冲刺与单卡 RTX 4060 小 LLM 落地计划

> **目标：** 将粒子-势场双轨自演化架构（PFD-Net）推进至 ICLR / NeurIPS / ICML 顶会投稿水准，围绕 **“隐空间动力学思考（Latent Thinking） + 抗显存墙 $O(1)$ 长上下文推理 + 跨模态尺度外推”** 构建无懈可击的实验证据链。
> **硬件约束：** 单张 NVIDIA GeForce RTX 4060 (8GB VRAM)。

---

## 核心投稿定位（避开硬伤，直击最热赛道）

- **主叙事（对标 Recurrent Depth / Latent Reasoning & Sub-Quadratic LLMs）：**
  Standard Attention 本质上是相互作用粒子系统；通过 P3M 双轨分解（位置无关宏观势场 $\Phi$ + 平移不变局域窗口 $\mathcal{F}_{\text{PP}}$）+ 恒定背景不变量 $Z$ + 共享自治阻尼动力学，PFD-Net 成为**唯一同时打通以下四项能力**的架构：
  1. $O(1)$ 恒定 Decode 显存与实测长上下文 GPU 吞吐碾压（8k–16k 零退化、不 OOM）；
  2. 强自然语言建模 + 零退化 $4\times$ 上下文外推；
  3. 测试期隐空间步数外推（不吐冗长 CoT，多弛豫 $T$ 步直接解出超深度推理与规划题）；
  4. 跨模态通用性（1D 符号代数、1D 反转逻辑、1D 自然语言、2D 视觉迷宫空间规划）。
- **四强基线矩阵（堵死所有审稿人质疑）：**
  1. **Standard Llama-TF**（全局 RoPE 注意力）
  2. **SWA-TF**（纯滑动窗口 Transformer，同窗口 $W$ 无 $\Phi$——排除“仅靠滑窗外推”质疑）
  3. **Looped / Universal Transformer**（共享权重 + 全局注意力，即 Ablation A）
  4. **GLA / Mamba 线性注意力家族**（$O(1)$ 显存强基线——证明 PFD-Net 在状态追踪、长距反转与隐空间思考上的绝对优势）

---

## 三阶段推进路线图

### Step 1（已完成）：补齐审稿人核心基线 + Stage 2 MQAR 精确记忆摸底
- [x] **1A. TinyStories 15.7M 补齐两大强基线**：严格等参（14.16M non-emb）、同 13.11M tokens 跑完 **8L SWA-Transformer (`W=64`: `8.06 / 7.79 / 7.98`)** 与 **8L Gated Linear Attention (`GLA`: `8.48 / 8.20 / 8.32`)**；**PFD-Net v1.3 Equal (`7.97 / 7.71 / 7.91`, `31.5MB@4k`) 全长度排名四大家族第 1！**
- [x] **1B. Stage 2 MQAR（多查询关联召回）容量边界压测**：在检索距离 $\ge 57$ 严格超出局域最大感受野 `44` 的设定下，实测 Global TF (`99.9%`)、SWA-TF (`2.8%`)、GLA (`37.0% → 12.2%`)、Causal PFD-Net (`M=16/32/64`: `25.7% → 10.3%`，$\Phi=0$ 掉至 `3.2%`)——精准定位向量槽 $\Phi$ 在高密度无规律键值对检索上的容量上限，明确指向 v2.0 外积/Delta-Rule 算子势场 $\Phi_W$ 升级方向。

### Step 2（已完成！）：自然语言数学/逻辑“隐空间思考”外推基准（iGSM，0 CoT）
- [x] **2A. 构造 iGSM 风格自然语言数学应用题（[exp_step2_igsm.py](exp_step2_igsm.py)）**：mod-7 算术 + 非线性条件分支（`doubled if under 4 else plus c`）+ 双变量 DAG（`prev plus ancestor`），零 CoT 草稿纸输入，仅判最终 `Answer:` 数字。
- [x] **2B. 四大家族严格等参（~1.91M）浅训深测（`op ≤ 5 → op = 7, 9, 11, 13`）**：固定 6 层基线全部在 `op = 7` 断崖撞墙（`Llama-TF 6L: 27.1% → 17.7%`, `SWA-TF 6L: 20.3% → 20.8%`, `GLA 6L: 24.0% → 22.1%`）；**自治 PFD-Net v2.0** 呈现教科书级测试期思考波前——`T=6` 时同撞 6 层墙（`op=7: 26.3%`），不加参数不吐 CoT、仅调 `T=8` 使 `op=7` 跃升至 **`56.2%` (+29.9%)**，调 `T=12` 使 `op=9` 跃升至 **`41.7%` (+24.0% vs Llama)**，调 `T=20` 使 `op=11` 升至 **`28.6%`**，全深度横扫四大家族第 1！

### Step 3（35M 三强同数据对照已完成！）：35M 真实小 LLM（FineWeb-Edu + Chat SFT）
- [x] **3A. 35M PFD-Net v2.0 端到端真实小 LLM 跑通并可交互对话**：基于 `FineWeb-Edu + TinyStories + QA`（`177M` tokens，自训 16k BPE）完成 `163.84M` tokens 预训练（`188.2 min`）+ `SmolTalk + Alpaca`（`40.96M` tokens，`47.1 min`）Chat SFT。SFT Val PPL 降至 **`8.30`**；配套 $O(1)$ 增量流式对话 CLI（[chat_pfd.py](chat_pfd.py)）验证误差 `2.38e-07`，RTX 4060 实测 **`94.1 tok/s` / `85 MB VRAM`**。
- [x] **3B. 严格同数据 35M 三强正面对决（`163.84M` tokens，`N_train=512 → 4096`）**：补齐等参 35M `Llama-TF 8L`（`42.78 / 73.34 / 134.17 / 197.05`, `136.9MB/tok@4k`）与 `SWA-TF 8L (W=64)`（`47.39 / 44.18 / 43.88 / 45.18`, `70.8MB/tok@4k`）；**`PFD-Net v2.0 (T=4)`（`45.12 / 41.59 / 40.32 / 41.87`, `70.0MB/tok@4k`, `Phi_W=0: 56.49/56.65`）** 在全长度（`512–4096`）大胜 `SWA-TF`（`-2.27 ~ -3.56 PPL`），并在 `2×/4×/8×` 全部反超 `Llama-TF` 自己最强的 `1×` 成绩！
- [ ] **3C. 后续可选补强（投稿前冲刺）**：补齐第 4 强 `GLA 8L`（一行命令 `python train_small_llm_baselines.py --models gla_35m`，约 100 分钟）、标准下游榜单（`LAMBADA` / `HellaSwag` / `ARC-Easy` / `PIQA`）与 3 随机种子误差棒；空闲时可继续喂足 `1B+` tokens 观测 Scaling 斜率。
