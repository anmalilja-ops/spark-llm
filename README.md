# PlainLoopMoE (V9) — Token-Adaptive Mixture-of-Expert-Loops LLM

**PlainLoopMoE** is an experimental **121.2M-parameter** causal language model featuring **token-level adaptive compute routing** (`0x` skip, `1x` standard, and `2x` recurrent loop experts) paired with a self-regulating **Spring-Weighted Sleeping Beauty LR** controller.

Built from scratch in a single standalone PyTorch script (`PlainLoopMoE_100M_V9.py`) on a single **RTX 4070 Ti (12 GB)**, the model dynamically allocates compute per token across a `4096`-token context window while training on streaming OpenWebText.

---

## Observed Results (Single RTX 4070 Ti)

Evaluated every `5M` tokens on **128 fixed OpenWebText validation batches** (`524,288` tokens) and **128 fixed zero-shot Wikipedia batches** (`524,288` tokens, never seen during training), using the GPT-2 tokenizer (`50,257` vocab) at `SeqLen = 4096`:

| Checkpoint | Batch Size | Tokens Seen | `owt_val` Loss | Zero-Shot `wiki_val` Loss | Throughput | Expert Routing (`0x` / `1x` / `2x`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v9_best` (2.28B)** | `262,144 tok/step` | **`2,280.06M`** | **`3.3790`** | **`4.1101`** | `26.0k tok/s` | `24.4%` / `59.5%` / `16.0%` |
| **`v9_best` (2.29B)** | `262,144 tok/step` | **`2,290.02M`** | **`3.3739`** | **`4.1210`** | **`31.1k tok/s`** | `24.9%` / `58.9%` / `16.2%` |

* **GPT-2 Small Parity with Fewer Active FLOPs:** At ~2.3B tokens on OpenWebText, `owt_val = 3.3739` matches standard dense 124M GPT-2 baselines (`~3.35–3.45`) while skipping the expert MLP completely (`E0(0x)`) on ~25% of tokens.

---

## How PlainLoopMoE V9 Works

* **Backbone (`121.2M` parameters):** `7` base Transformer blocks + `1` Mixture-of-Expert-Loops layer (`DIM = 768`, `12` heads, `MLP_HIDDEN = 2304`, `SEQ_LEN = 4096`), built with **RoPE**, **QK-Norm**, **RMSNorm**, **SwiGLU**, zero-initialized output projections, tied embeddings, and **Gemma-style soft-capped logits** (`30.0 * tanh(logits / 30.0)`).
* **Mixture-of-Expert-Loops (`LOOP_COUNTS = [0, 1, 1, 1, 2]`):**
  * **`E0 (0x)` — Compute Skip:** Bypasses the expert MLP entirely (~24.8% of tokens) to save compute on easy predictions.
  * **`E1–E3 (1x)` — Standard Experts:** Routes tokens through one of three specialized single-pass SwiGLU experts (~59.0% combined).
  * **`E4 (2x)` — Turbo Recurrent Loop:** Runs a second pass through shared causal attention and the `E4` SwiGLU expert (~16.2% of tokens) for deeper latent refinement on harder tokens.
* **Gumbel-Softmax + Straight-Through Estimator (STE):** Anneals Gumbel routing noise (`0.5 -> 0.1` over `1B` tokens) with an STE gate (`1.0 + gate_weights - gate_weights.detach()`) and auxiliary load-balancing loss (`0.05`) to prevent expert collapse.
* **Spring-Weighted Sleeping Beauty LR:** Recalculates the learning rate every `10M` tokens directly from spring-damped `smooth_loss` headroom (`LOSS_FLOOR = 2.60`, `LR_EXPONENT = 1.15`, bounded within `[3e-5, 6e-4]` and capped at `±12%` per update) instead of relying on a fixed step horizon.

---

## Setup & Running `PlainLoopMoE_100M_V9.py`

### 1. Requirements
* Python **3.10** or **3.11** (64-bit)
* NVIDIA GPU with CUDA and `bfloat16` support (tested on RTX 4070 Ti 12 GB)

### 2. Install Dependencies

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install datasets transformers
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch datasets transformers
```

### 3. Run or Resume Training
```powershell
py -3.11 PlainLoopMoE_100M_V9.py
```

* **Automatic Resume:** Running the script automatically detects and resumes from `plain_loop_moe_100m_v9_latest.pt` (or `plain_loop_moe_100m_v9_best.pt`), restoring model weights, AdamW momentum buffers, token count, and Spring LR state.
* **Custom Checkpoint / Fresh Run:**
  ```powershell
  py -3.11 PlainLoopMoE_100M_V9.py --resume path/to/checkpoint.pt
  py -3.11 PlainLoopMoE_100M_V9.py --fresh
  ```
* **Safe Exit:** Press **`Ctrl + C`** anytime to pause and save `plain_loop_moe_100m_v9_latest.pt` atomically.

### 4. Useful Settings Inside `PlainLoopMoE_100M_V9.py`
* **`MICRO_BATCH` & `GRAD_ACCUM`:** Default `1` and `64` at `SEQ_LEN = 4096` (`262,144 tok/step`). Reduce `GRAD_ACCUM` to `16` (`65,536 tok/step`) for 4x more frequent optimizer updates.
* **`MAX_TOKENS`:** Default `10_000_000_000` (`10B` tokens). Because LR is loss-driven rather than `MAX_TOKENS`-driven, you can raise or lower this ceiling freely.
* **`LOOP_COUNTS`:** Customize expert depths (e.g., `[0, 1, 1, 1, 2]`) to experiment with skip vs. multi-loop compute budgets.

### 5. Reading the Log Lines
```text
🌸 [10M LR UPDATE] tok 2290.02M | smooth_loss 3.3856 -> lr 0.000118
🌟 [5M] tok 2290.02M | train 3.3004 | owt_val 3.3739 | wiki_val 4.1210 | Val Experts: [E0(0x): 24.9% | E1(1x): 19.2% | E2(1x): 19.1% | E3(1x): 20.6% | E4(2x): 16.2%] | lr: 0.000118 (s_loss:3.3856) |  30.3k tok/s
   [SAVED BEST] plain_loop_moe_100m_v9_best.pt owt_val=3.3739 (wiki_val=4.1210)
```
* `train` — Average training cross-entropy loss over the last `5M` tokens
* `owt_val` — Validation loss on 128 fixed held-out OpenWebText batches
* `wiki_val` — Zero-shot validation loss on 128 fixed Wikipedia batches
* `Val Experts` — Percentage of validation tokens routed to `E0(0x)` skip, `E1–E3(1x)` standard, and `E4(2x)` turbo loop
* `s_loss` / `lr` — Spring-damped loss tracker and current learning rate
* `[SAVED BEST]` — New lowest `owt_val` saved to `plain_loop_moe_100m_v9_best.pt`

---

## Files

* `PlainLoopMoE_100M_V9.py` — Standalone V9 training script (MoE-Loops + Spring Sleeping Beauty LR + dual fixed OWT/Wiki evaluation)
* `LICENSE` — License terms

---

## License

Released under the **Noncommercial & Attribution License** — see [`LICENSE`](LICENSE) for full terms. Free for noncommercial, academic, and personal use with attribution to **anmalilja-ops**; commercial use requires a separate paid license.
