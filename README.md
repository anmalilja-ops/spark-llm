# SPARK — 100% No-Backprop Causal Language Model

**SPARK** is an experimental ~52.2M-parameter (20.0M transformer body + 32.2M tied GPT-2 embeddings) causal language model trained **completely without `torch.autograd` or backpropagation** (`torch.no_grad()` throughout).

Built from scratch in Python and PyTorch on a single **RTX 4070 Ti (12 GB)**, SPARK uses Kolen-Pollack weight mirroring, local `bfloat16` attention-head updates, multi-scale causal decay biases, and path-routed SwiGLU to train smoothly on streaming OpenWebText.

For detailed failure-mode diagnostics and technical findings, see [`RESEARCH_NOTE.md`](RESEARCH_NOTE.md).

---

## Observed Results (Single RTX 4070 Ti)

Evaluated on held-out **OpenWebText (`owt`)** and **WikiText-2 test (`wiki`)** 1024-token blocks (GPT-2 tokenizer, `50,257` vocab):

| Model | Batch Size | Tokens Observed | `owt` Val Loss | `wiki` Val Loss | Throughput | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SPARK_v4`** | `4,096 tok/step` | **`97.01M`** | **`4.6407`** | **`6.1374`** | `~28.5k–33.1k tok/s` | Stabilized baseline |
| **`SPARK_v5`** | `16,384 tok/step` | **`32.01M`** | **`5.2606`** | **`6.9349`** | **`~31.8k tok/s`** | `x=3.02`, `r_ent=0.93`, `skp=65` |

---

## How SPARK Works (No Autograd)

* **Architecture (`~52.2M` total / `20.0M` body):** 4 layers, `640` dim, `10` heads (`head_dim = 64`), `1024` context length, RoPE + QK-Norm, multi-scale causal log-decay biases (`LAYER_DECAYS`), parallel depthwise short-conv (`kernel = 4`), and path-routed SwiGLU (`1536` hidden, `8` paths, `4` active per token).
* **Kolen-Pollack Weight Mirroring:** Feedback matrices (`B_v`, `B_conv`, `B_mlp`) smoothly track forward weights (`w_o`, `w_conv_proj`, `w_down`) so local credit aligns over training.
* **Local Attention-Head Updates:** Exact local `Q/K/V` updates are computed in `bfloat16` inside `torch.no_grad()` directly from `e_v = e_layer @ B_v` through the attention softmax, RoPE inverse, and QK-Norm Jacobian.
* **Cross-Layer Credit (`SPARK_v5`):**
  * *Cross-Layer Output Readout:* Learned `softmax` weights blend `[x_0, ..., x_L]` into the final RMSNorm so early layers get direct output credit.
  * *Value Residual:* Upper layers blend Layer 0's `v_0` via learned `sigmoid` gates.
* **Stability Suite (`SPARK_v5`):** Smooth `tanh` soft-caps on SwiGLU (`±8.0`) and router logits (`±4.0`), path load-balancing, logit Z-loss (`1e-4`), outlier batch spike skipping, exponential norm rev-limiter, auto-rollback on validation spikes, and Windows lock-retry saving.

---

## Setup & Running the `.py` File

### 1. Requirements
* Python **3.10** or **3.11** (64-bit)
* NVIDIA GPU with CUDA recommended (runs in ~2.4–3.6 GB VRAM)

### 2. Install Dependencies

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install datasets transformers
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch datasets transformers
```

*(If you already have CUDA PyTorch installed globally, you only need `pip install datasets transformers`.)*

### 3. Run Training
```powershell
py -3.11 SPARK_v5.py
```
*(Or `python SPARK_v5.py` inside your activated environment.)*

* First run streams OpenWebText directly from Hugging Face and builds the validation blocks automatically.
* Press **`Ctrl + C`** anytime to safely save and exit. Running the same command again resumes automatically from `checkpoints_spark_v5/spark_v5_ckpt.pt`.

### 4. Useful Settings Inside `SPARK_v5.py`
* **`MICRO_BATCH` & `ACCUM_STEPS`:** Default `4` and `4` (`16,384 tok/step`, ~2.4 GB VRAM). Lower `MICRO_BATCH` to `2` (`ACCUM_STEPS = 8`) for <2 GB VRAM, or set `ACCUM_STEPS = 1` for fast `4,096 tok/step` updates.
* **`MAX_TOKENS`:** Set to `100_000_000` for quick ~1-hour tests, `250_000_000` for standard runs, or `2_000_000_000` for long runs.
* **`SAVE_DIR`:** Change folder name when testing new configs so checkpoints don't overwrite each other.

### 5. Reading the Log Line
```text
step 3013 | tok 32.01M | train 5.4263 | owt 5.2606 | wiki 6.9349 | emb 0.0311 x 3.02 r_ent 0.93 gn 0.95 | lr 0.000291 | skp 65 | 31787 tok/s [best]
```
* `train` — Average training cross-entropy loss since last print
* `owt` / `wiki` — Validation loss on held-out OpenWebText / WikiText-2
* `emb` — `tok_emb` RMS norm
* `x` — Final residual stream RMS before output normalization
* `r_ent` — Minimum SwiGLU router entropy across layers (`~0.6–1.5` = healthy path diversity)
* `gn` — Peak raw gradient norm since last print
* `skp` — Outlier batches skipped by the spike filter
* `[best]` — New lowest `owt` validation loss saved to `spark_v5_best.pt`

---

## Files

* `SPARK_v5.py` — Cross-layer readout + value residual + local `bf16` attention updates + collapse guard suite
* `SPARK_v4.py` — Earlier stabilized baseline (`97.01M` tokens run, `owt 4.6407`)
* `RESEARCH_NOTE.md` — Technical write-up of mechanisms, collapse diagnostics, and results
* `LICENSE` — License terms

---

## License

Released under the **SPARK Noncommercial & Attribution License v1.0** — see [`LICENSE`](LICENSE) for full terms. Free for noncommercial, academic, and personal use with attribution to **anmalilja-ops**; commercial use requires a separate paid license.
