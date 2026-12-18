"""
SPARK v5 - CROSS-RESIDUAL + VALUE-RESIDUAL + 2B STABILITY SUITE (100% NO-BACKPROP)
  - autograd: OFF (torch.no_grad throughout)
  - Architecture: 4 Layers, 640-dim, 1536 SwiGLU (8 paths, 4 active), Trainable W_qk/V/O/Conv
  - Upgrades:
      1. Cross-Layer Output Readout (softmax-weighted skip from x_0..x_L into h_final)
      2. Value Residual (Layer 0 v_0 blended into Layers 1..L-1 via sigmoid gate)
      3. Local bf16 Attention-Head QK/V updates via B_v (no random B_qk)
      4. SwiGLU (±8) & Router (±4) smooth tanh soft-caps + load balancing
      5. Collapse Suite: live x_rms / r_ent / gn_max, batch spike filter,
         exponential rev-limiter decay, auto-rollback to best, & Windows lock-retry save
"""

import os, math, time, queue, threading, random, zlib
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

MAX_SEQ_LEN = 1024
VAL_BLOCK = 1024
VAL_BLOCKS = 12
MAX_TOKENS = 250_000_000     # Set to 100_000_000 for quick 100M tests or 2_000_000_000 for 2B!
PRINT_TOKENS = 1_000_000
SAVE_TOKENS = 25_000_000

MICRO_BATCH = 2
ACCUM_STEPS = 8

SAVE_DIR = "checkpoints_spark_v5"
os.makedirs(SAVE_DIR, exist_ok=True)
CKPT_PATH = os.path.join(SAVE_DIR, "spark_v5_ckpt.pt")
BEST_PATH = os.path.join(SAVE_DIR, "spark_v5_best.pt")
LOG_PATH = os.path.join(SAVE_DIR, "train_log.txt")
SEED = 1337

CONFIG = {
    # ── 1. Model Dimensions (~52.2M total; change NUM_LAYERS=8, EMBED_DIM=512, N_HEADS=8, MLP_HIDDEN=1280 for 52M-deep) ──
    "EMBED_DIM": 640,
    "N_HEADS": 10,           # 640 / 10 = 64 head_dim
    "MLP_HIDDEN": 1536,
    "NUM_LAYERS": 4,
    "CONV_KERNEL": 4,

    # ── 2. Path-Routed SwiGLU ──
    "NUM_PATHS": 8,
    "ACTIVE_PATHS": 4,
    "PATH_EXPLORE": 0.05,
    "REWARD_WEIGHT": 0.25,

    # ── 3. Multi-Scale Retention & Feedback Mirroring ──
    "LAYER_DECAYS": [
        (0.20, 0.45),        # Layer 1: immediate grammar
        (0.45, 0.70),        # Layer 2: phrases & syntax
        (0.72, 0.90),        # Layer 3: sentences & clauses
        (0.92, 0.998),       # Layer 4: full document context
    ],
    "KP_RATE": 0.002,

    # ── 4. Easy Soft Retention (ret) Curve Settings ──
    "RET_MIN": 0.001,
    "RET_MAX": 0.05,
    "RET_LOSS_START": 8.5,
    "RET_LOSS_END": 4.8,
    "RET_CURVE_POW": 2.0,
    "RET_VOLATILITY": 0.08,
    "RET_WINDOW": 15,

    # ── 5. Optimizer & Collapse Guard Settings ──
    "LR_MAX": 3e-4,
    "LR_MIN": 1e-5,
    "WARMUP_TOKENS": 4_000_000,
    "BETA1": 0.95,
    "BETA2": 0.995,
    "WEIGHT_DECAY": 0.10,
    "Z_LOSS_WEIGHT": 1e-4,
    "GRAD_CLIP": 0.5,
    "ROPE_BASE": 10000.0,

    # Collapse / Rev-limiter thresholds
    "SPIKE_DELTA": 2.0,          # Skip batch if loss > ema + 2.0
    "ROLLBACK_DELTA": 0.60,      # Auto-rollback if owt_val > best_owt + 0.60
    "EMB_RMS_LIMIT": 0.08,       # Rev-limiter starts above this emb_rms
    "X_RMS_LIMIT": 12.0,         # Rev-limiter starts above this x_rms
}

torch.manual_seed(SEED)
random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained("gpt2")
tok.model_max_length = 1_000_000
EOS = tok.eos_token_id
VOCAB = len(tok)

def log_line(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def get_decay_range(layer_idx, num_layers):
    decays = CONFIG["LAYER_DECAYS"]
    if len(decays) == num_layers:
        return decays[layer_idx]
    t = layer_idx / max(1, num_layers - 1)
    d_min = 0.20 + t * (0.92 - 0.20)
    d_max = 0.45 + t * (0.998 - 0.45)
    return (d_min, d_max)

# ---------------- Data Streamers ----------------
LOAD_LOCK = threading.Lock()

def load_openwebtext():
    try:
        return load_dataset("Skylion007/openwebtext", split="train", streaming=True)
    except Exception:
        return load_dataset("Skylion007/openwebtext", revision="refs/convert/parquet",
                            split="train", streaming=True)

def is_val(txt):
    return zlib.crc32(txt.encode("utf-8", "ignore")) % 20 == 0

def worker(q, stop):
    wtok = AutoTokenizer.from_pretrained("gpt2")
    wtok.model_max_length = 1_000_000
    while not stop.is_set():
        try:
            with LOAD_LOCK:
                ds = load_openwebtext()
            for row in ds:
                if stop.is_set(): return
                txt = (row.get("text") or "").strip()
                if len(txt) <= 80 or is_val(txt): continue
                item = torch.tensor(wtok.encode(txt) + [EOS], dtype=torch.long)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=1.0)
                        break
                    except queue.Full:
                        continue
        except Exception:
            time.sleep(3)

def build_owt_val_blocks():
    with LOAD_LOCK:
        ds = load_openwebtext()
    ids, need = [], VAL_BLOCKS * VAL_BLOCK + 1
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) <= 80 or not is_val(txt): continue
        ids.extend(tok.encode(txt) + [EOS])
        if len(ids) >= need: break
    ids = torch.tensor(ids[:need], dtype=torch.long)
    return [(ids[i * VAL_BLOCK:(i + 1) * VAL_BLOCK].unsqueeze(0).contiguous(),
             ids[i * VAL_BLOCK + 1:(i + 1) * VAL_BLOCK + 1].contiguous()) for i in range(VAL_BLOCKS)]

def build_wiki_val_blocks():
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids, need = [], VAL_BLOCKS * VAL_BLOCK + 1
    for row in ds:
        txt = (row.get("text") or "").strip()
        if not txt: continue
        ids.extend(tok.encode(txt + "\n"))
        if len(ids) >= need: break
    ids = torch.tensor(ids[:need], dtype=torch.long)
    return [(ids[i * VAL_BLOCK:(i + 1) * VAL_BLOCK].unsqueeze(0).contiguous(),
             ids[i * VAL_BLOCK + 1:(i + 1) * VAL_BLOCK + 1].contiguous()) for i in range(VAL_BLOCKS)]

# ---------------- Model (100% No-Backprop) ----------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.register_buffer("weight", torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(norm + self.eps).to(x.dtype)) * self.weight

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=MAX_SEQ_LEN, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x):
        T = x.size(-2)
        cos = self.cos_cached[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
        half = x.shape[-1] // 2
        rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rotated * sin

    def inverse(self, x):
        T = x.size(-2)
        cos = self.cos_cached[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:T].to(x.dtype).unsqueeze(0).unsqueeze(0)
        half = x.shape[-1] // 2
        rotated_inv = torch.cat([x[..., half:], -x[..., :half]], dim=-1)
        return x * cos + rotated_inv * sin

class SparkV5Block(nn.Module):
    def __init__(self, layer_idx, dim, n_heads, mlp_hidden, decay_range, rope, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.mlp_hidden = mlp_hidden
        self.num_paths = CONFIG["NUM_PATHS"]
        self.active_paths = CONFIG["ACTIVE_PATHS"]
        self.conv_k = CONFIG["CONV_KERNEL"]
        self.rope = rope

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        resid_std = 0.02 / math.sqrt(2 * CONFIG["NUM_LAYERS"])

        # Trainable Attention + Short-Conv
        self.w_qk = nn.Parameter(torch.randn(2 * dim, dim) * 0.02, requires_grad=False)
        self.w_v = nn.Parameter(torch.randn(dim, dim) * 0.02, requires_grad=False)
        self.w_o = nn.Parameter(torch.randn(dim, dim) * resid_std, requires_grad=False)

        w_conv_init = torch.zeros(dim, 1, self.conv_k)
        w_conv_init[:, 0, -1] = 1.0
        self.w_conv = nn.Parameter(w_conv_init, requires_grad=False)
        self.w_conv_proj = nn.Parameter(torch.randn(dim, dim) * resid_std, requires_grad=False)

        # Path-Routed SwiGLU
        self.w_router = nn.Parameter(torch.randn(self.num_paths, dim) * 0.02, requires_grad=False)
        self.w_gate_up = nn.Parameter(torch.randn(2 * mlp_hidden, dim) * 0.02, requires_grad=False)
        self.w_down = nn.Parameter(torch.randn(dim, mlp_hidden) * resid_std, requires_grad=False)

        # Feedback Mirroring Matrices (B)
        self.register_buffer("B_v", torch.randn(dim, dim) / math.sqrt(dim))
        self.register_buffer("B_conv", torch.randn(dim, dim) / math.sqrt(dim))
        self.register_buffer("B_mlp", torch.randn(dim, mlp_hidden) / math.sqrt(dim))

        # Multi-scale causal attention bias
        d_min, d_max = decay_range
        decays = torch.linspace(d_min, d_max, n_heads, dtype=torch.float32)
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        causal = dist >= 0
        bias = dist.clamp(min=0).unsqueeze(0) * torch.log(decays).view(n_heads, 1, 1)
        bias = bias.masked_fill(~causal.unsqueeze(0), float("-inf"))
        self.register_buffer("attn_bias", bias.unsqueeze(0), persistent=False)

        buf_pairs = [("qk", self.w_qk), ("v", self.w_v), ("o", self.w_o),
                     ("cv", self.w_conv), ("cp", self.w_conv_proj),
                     ("rt", self.w_router), ("gu", self.w_gate_up), ("dn", self.w_down)]

        # Value Residual Gate (Layers 1..L-1 blend Layer 0's v_0)
        if layer_idx > 0:
            self.v_res_logit = nn.Parameter(torch.tensor(-2.0), requires_grad=False)
            buf_pairs.append(("vr", self.v_res_logit))

        for name, p in buf_pairs:
            self.register_buffer(f"m_{name}", torch.zeros_like(p))
            self.register_buffer(f"v_{name}", torch.zeros_like(p))
            self.register_buffer(f"grad_acc_{name}", torch.zeros_like(p))

    def forward(self, x, train_mode=True, v0=None):
        B, T, D = x.shape
        H, d_h = self.n_heads, self.head_dim
        P, K_p = self.num_paths, self.active_paths
        N = B * T

        x_n1 = self.norm1(x)
        q_raw, k_raw = F.linear(x_n1, self.w_qk).chunk(2, dim=-1)
        v_raw = F.linear(x_n1, self.w_v)

        q_h = q_raw.view(B, T, H, d_h).transpose(1, 2)
        k_h = k_raw.view(B, T, H, d_h).transpose(1, 2)
        v_raw_h = v_raw.view(B, T, H, d_h).transpose(1, 2)

        if v0 is not None and self.layer_idx > 0:
            lam = torch.sigmoid(self.v_res_logit)
            v_h = (1.0 - lam) * v_raw_h + lam * v0
        else:
            v_h = v_raw_h

        q_inv_rms = torch.rsqrt(q_h.float().pow(2).mean(-1, keepdim=True) + self.q_norm.eps).to(q_h.dtype)
        q_unit = q_h * q_inv_rms
        q_n = q_unit * self.q_norm.weight

        k_inv_rms = torch.rsqrt(k_h.float().pow(2).mean(-1, keepdim=True) + self.k_norm.eps).to(k_h.dtype)
        k_unit = k_h * k_inv_rms
        k_n = k_unit * self.k_norm.weight

        q = self.rope(q_n)
        k = self.rope(k_n)

        if train_mode:
            q_bf, k_bf, v_bf = q.bfloat16(), k.bfloat16(), v_h.bfloat16()
            scores = torch.matmul(q_bf, k_bf.transpose(-2, -1)) / math.sqrt(d_h)
            scores = scores + self.attn_bias[:, :, :T, :T].to(torch.bfloat16)
            attn_probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_probs, v_bf).to(q.dtype)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v_h, attn_mask=self.attn_bias[:, :, :T, :T].to(q.dtype))
            attn_probs = None

        attn_flat = attn_out.transpose(1, 2).contiguous().view(B, T, D)

        x_pad = F.pad(x_n1.transpose(1, 2), (self.conv_k - 1, 0))
        conv_out = F.conv1d(x_pad, self.w_conv, groups=D).transpose(1, 2)

        x = x + F.linear(attn_flat, self.w_o) + F.linear(conv_out, self.w_conv_proj)

        x_n2 = self.norm2(x)
        r_logits = 4.0 * torch.tanh(F.linear(x_n2, self.w_router) / 4.0)
        r_probs = F.softmax(r_logits, dim=-1)
        r_scores = r_logits + (torch.randn_like(r_logits) * CONFIG["PATH_EXPLORE"] if train_mode else 0.0)

        top_vals, top_idx = torch.topk(r_scores, K_p, dim=-1)
        top_w = F.softmax(top_vals, dim=-1)
        path_mask = torch.zeros_like(r_logits).scatter_(-1, top_idx, top_w)

        gate_raw, up_raw = F.linear(x_n2, self.w_gate_up).chunk(2, dim=-1)
        gate = 8.0 * torch.tanh(gate_raw / 8.0)
        up = 8.0 * torch.tanh(up_raw / 8.0)

        act_raw = (F.silu(gate) * up).view(B, T, P, self.mlp_hidden // P)
        act_routed = (act_raw * path_mask.unsqueeze(-1)).reshape(B, T, self.mlp_hidden)
        x = x + F.linear(act_routed, self.w_down)

        if not train_mode:
            return x, None, v_raw_h

        hard_mask = torch.zeros_like(r_logits).scatter_(-1, top_idx, 1.0)
        cache = (x_n1.reshape(N, D), x_pad, attn_flat.reshape(N, D), conv_out.reshape(N, D),
                 q, k, v_h, v_raw_h, attn_out, attn_probs, q_unit, q_inv_rms, k_unit, k_inv_rms,
                 x_n2.reshape(N, D), gate.reshape(N, self.mlp_hidden), up.reshape(N, self.mlp_hidden),
                 act_raw.reshape(N, P, self.mlp_hidden // P), act_routed.reshape(N, self.mlp_hidden),
                 r_logits.reshape(N, P), r_probs.reshape(N, P), path_mask.reshape(N, P), hard_mask.reshape(N, P))
        return x, cache, v_raw_h


class SparkV5(nn.Module):
    def __init__(self):
        super().__init__()
        D = CONFIG["EMBED_DIM"]
        H = CONFIG["N_HEADS"]
        M = CONFIG["MLP_HIDDEN"]
        L = CONFIG["NUM_LAYERS"]

        self.tok_emb = nn.Parameter(torch.randn(VOCAB, D) * 0.02, requires_grad=False)
        self.register_buffer("m_emb", torch.zeros_like(self.tok_emb))
        self.register_buffer("v_emb", torch.zeros_like(self.tok_emb))
        self.register_buffer("grad_acc_emb", torch.zeros_like(self.tok_emb))

        # Cross-Layer Output Readout weights (x_0 .. x_L -> h_final)
        ro_init = torch.tensor([-1.5] * L + [1.5], dtype=torch.float32)
        self.readout_alpha = nn.Parameter(ro_init, requires_grad=False)
        self.register_buffer("m_ro", torch.zeros_like(self.readout_alpha))
        self.register_buffer("v_ro", torch.zeros_like(self.readout_alpha))
        self.register_buffer("grad_acc_ro", torch.zeros_like(self.readout_alpha))

        self.register_buffer("loss_baseline", torch.tensor(10.83, dtype=torch.float32))
        self.register_buffer("gn_max_buf", torch.tensor(0.0, dtype=torch.float32), persistent=False)

        self.current_retain = CONFIG["RET_MIN"]
        self.current_damp = 0.10
        self.last_x_rms = 0.02
        self.last_r_ent = 2.08
        self.spikes_skipped = 0

        self.rope = RotaryEmbedding(D // H, max_seq_len=MAX_SEQ_LEN, base=CONFIG["ROPE_BASE"])
        self.layers = nn.ModuleList([
            SparkV5Block(i, D, H, M, get_decay_range(i, L), self.rope)
            for i in range(L)
        ])

    @torch.no_grad()
    def zero_grad_acc(self):
        self.grad_acc_emb.zero_()
        self.grad_acc_ro.zero_()
        for layer in self.layers:
            layer.grad_acc_qk.zero_()
            layer.grad_acc_v.zero_()
            layer.grad_acc_o.zero_()
            layer.grad_acc_cv.zero_()
            layer.grad_acc_cp.zero_()
            layer.grad_acc_rt.zero_()
            layer.grad_acc_gu.zero_()
            layer.grad_acc_dn.zero_()
            if layer.layer_idx > 0:
                layer.grad_acc_vr.zero_()

    def _apply_step(self, param, grad, m_buf, v_buf, step, lr, extra_decay=0.0):
        gn = grad.norm()
        if not torch.isfinite(gn):
            return
        self.gn_max_buf = torch.maximum(self.gn_max_buf, gn)
        clip = CONFIG["GRAD_CLIP"]
        grad = grad * (clip / (gn + 1e-6)) if gn > clip else grad
        b1, b2, eps = CONFIG["BETA1"], CONFIG["BETA2"], 1e-8
        m_buf.mul_(b1).add_(grad, alpha=1.0 - b1)
        v_buf.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        m_hat = m_buf / (1.0 - b1 ** step)
        v_hat = v_buf / (1.0 - b2 ** step)
        param.mul_(1.0 - lr * (CONFIG["WEIGHT_DECAY"] + extra_decay))
        param.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

    @torch.no_grad()
    def forward_accumulate(self, idx, targets, seen_tokens=0):
        B, T = idx.shape
        D = CONFIG["EMBED_DIM"]
        P = CONFIG["NUM_PATHS"]
        K_p = CONFIG["ACTIVE_PATHS"]
        N = B * T

        x = F.embedding(idx, self.tok_emb)
        streams = [x]
        caches = []
        v0 = None
        for i, layer in enumerate(self.layers):
            x, cache, v_raw_h = layer(x, train_mode=True, v0=v0)
            if i == 0:
                v0 = v_raw_h
            streams.append(x)
            caches.append(cache)

        alpha_w = F.softmax(self.readout_alpha, dim=0)
        x_out = sum(alpha_w[i] * streams[i] for i in range(len(streams)))

        rms_x = x_out.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        h_final = x_out.float() / rms_x
        logits = F.linear(h_final, self.tok_emb.float())

        logits_flat = logits.reshape(N, VOCAB)
        tgt_flat = targets.reshape(N)
        h_flat = h_final.reshape(N, D)

        loss_per_tok = F.cross_entropy(logits_flat, tgt_flat, reduction="none")
        loss = loss_per_tok.mean().item()

        # Batch Spike Filter (don't poison Adam on garbage outlier batches)
        if not math.isfinite(loss) or (seen_tokens > 1_000_000 and loss > self.loss_baseline.item() + CONFIG["SPIKE_DELTA"]):
            self.spikes_skipped += 1
            self.zero_grad_acc()
            return loss, True

        self.last_x_rms = rms_x.mean().item()
        self.loss_baseline.mul_(0.99).add_(loss, alpha=0.01)
        reward_t = (self.loss_baseline - loss_per_tok).clamp(-3.0, 3.0).unsqueeze(1)

        log_z = torch.logsumexp(logits_flat, dim=-1, keepdim=True)
        dlogits = F.softmax(logits_flat, dim=-1)
        dlogits.mul_(1.0 + 2.0 * CONFIG["Z_LOSS_WEIGHT"] * log_z)
        dlogits.scatter_add_(-1, tgt_flat.unsqueeze(-1),
                             torch.full((N, 1), -1.0, device=DEVICE, dtype=dlogits.dtype))
        dlogits.div_(N * ACCUM_STEPS)

        e_h = torch.mm(dlogits, self.tok_emb.float())
        e_readout = (e_h - h_flat * (e_h * h_flat).mean(dim=-1, keepdim=True)) / rms_x.reshape(N, 1)

        g_emb = torch.mm(dlogits.t(), h_flat)

        # Cross-layer readout alpha update (exact local softmax gradient)
        g_alpha_w = torch.stack([(e_readout * s.reshape(N, D)).sum() for s in streams])
        dot_a = (alpha_w * g_alpha_w).sum()
        self.grad_acc_ro.add_((alpha_w * (g_alpha_w - dot_a)) / ACCUM_STEPS)

        damp = self.current_damp
        e_layer = alpha_w[len(self.layers)] * e_readout
        g_v0_acc = torch.zeros_like(v0)
        min_r_ent = 99.0

        for l_idx in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[l_idx]
            (x_n1, x_pad, attn_flat, conv_out,
             q, k, v_h, v_raw_h, attn_out, attn_probs, q_unit, q_inv_rms, k_unit, k_inv_rms,
             x_n2, gate, up, act_raw, act_routed, r_logits, r_probs, path_mask, hard_mask) = caches[l_idx]

            H, d_h = layer.n_heads, layer.head_dim

            r_ent = -(r_probs * (r_probs + 1e-9).log()).sum(-1).mean().item()
            if r_ent < min_r_ent:
                min_r_ent = r_ent

            layer.grad_acc_dn.add_(torch.mm(e_layer.t(), act_routed) / ACCUM_STEPS)
            layer.grad_acc_o.add_(torch.mm(e_layer.t(), attn_flat) / ACCUM_STEPS)
            layer.grad_acc_cp.add_(torch.mm(e_layer.t(), conv_out) / ACCUM_STEPS)

            # Local attention-head error via B_v in bf16 (100% no-backprop)
            e_v = torch.mm(e_layer, layer.B_v)
            e_v_bf = e_v.view(B, T, H, d_h).transpose(1, 2).bfloat16()
            q_bf, k_bf, v_bf = q.bfloat16(), k.bfloat16(), v_h.bfloat16()
            attn_out_bf = attn_out.bfloat16()

            g_v_h = torch.matmul(attn_probs.transpose(-2, -1), e_v_bf).to(x_n1.dtype)

            # Value Residual gradient routing (Layers 1..L-1 -> Layer 0 v_0)
            if l_idx > 0:
                lam = torch.sigmoid(layer.v_res_logit)
                g_v_raw_h = (1.0 - lam) * g_v_h
                g_v0_acc.add_(lam * g_v_h)
                g_lam = ((v0 - v_raw_h) * g_v_h).sum() * lam * (1.0 - lam)
                layer.grad_acc_vr.add_(g_lam / ACCUM_STEPS)
            else:
                g_v_raw_h = g_v_h + g_v0_acc

            g_v = g_v_raw_h.transpose(1, 2).contiguous().view(N, D)
            layer.grad_acc_v.add_(torch.mm(g_v.t(), x_n1) / ACCUM_STEPS)

            g_A = torch.matmul(e_v_bf, v_bf.transpose(-2, -1))
            dot_ev_out = (e_v_bf * attn_out_bf).sum(dim=-1, keepdim=True)
            g_scores = attn_probs * (g_A - dot_ev_out) / math.sqrt(d_h)

            g_q = torch.matmul(g_scores, k_bf).to(x_n1.dtype)
            g_k = torch.matmul(g_scores.transpose(-2, -1), q_bf).to(x_n1.dtype)

            g_q_n = layer.rope.inverse(g_q)
            g_k_n = layer.rope.inverse(g_k)

            g_q_unit = g_q_n * layer.q_norm.weight
            g_q_raw = q_inv_rms * (g_q_unit - q_unit * (g_q_unit * q_unit).mean(dim=-1, keepdim=True))

            g_k_unit = g_k_n * layer.k_norm.weight
            g_k_raw = k_inv_rms * (g_k_unit - k_unit * (g_k_unit * k_unit).mean(dim=-1, keepdim=True))

            g_qk = torch.cat([
                g_q_raw.transpose(1, 2).contiguous().view(N, D),
                g_k_raw.transpose(1, 2).contiguous().view(N, D),
            ], dim=-1)
            layer.grad_acc_qk.add_(torch.mm(g_qk.t(), x_n1) / ACCUM_STEPS)

            e_conv = torch.mm(e_layer, layer.B_conv).view(B, T, D).permute(0, 2, 1).unsqueeze(-1)
            x_unfold = x_pad.unfold(-1, layer.conv_k, 1)
            g_conv = (e_conv * x_unfold).sum(dim=(0, 2)).unsqueeze(1) / ACCUM_STEPS
            layer.grad_acc_cv.add_(g_conv)

            e_mlp = torch.mm(e_layer, layer.B_mlp).view(N, P, layer.mlp_hidden // P)
            e_mlp_routed = (e_mlp * path_mask.unsqueeze(-1)).reshape(N, layer.mlp_hidden)

            sig_g = torch.sigmoid(gate)
            silu_g = gate * sig_g
            dsilu_g = sig_g * (1.0 + gate * (1.0 - sig_g))
            d_tanh_g = 1.0 - (gate / 8.0).pow(2)
            d_tanh_u = 1.0 - (up / 8.0).pow(2)
            e_gate_up = torch.cat([e_mlp_routed * up * dsilu_g * d_tanh_g,
                                   e_mlp_routed * silu_g * d_tanh_u], dim=-1)
            layer.grad_acc_gu.add_(torch.mm(e_gate_up.t(), x_n2) / ACCUM_STEPS)

            path_credit = (e_mlp * act_raw).sum(dim=-1)
            g_r_credit = path_mask * (path_credit - (path_mask * path_credit).sum(dim=-1, keepdim=True))
            g_r_reward = -(reward_t * (hard_mask / K_p - r_probs)) / N
            mean_p = r_probs.mean(dim=0, keepdim=True)
            g_r_balance = 0.02 * (mean_p - 1.0 / P) / N
            d_tanh_r = 1.0 - (r_logits / 4.0).pow(2)
            g_r_total = (g_r_credit + CONFIG["REWARD_WEIGHT"] * g_r_reward + g_r_balance) * d_tanh_r
            g_router = torch.mm(g_r_total.t(), x_n2) / ACCUM_STEPS
            layer.grad_acc_rt.add_(g_router)

            fb = torch.mm(e_gate_up, layer.w_gate_up) + torch.mm(g_v, layer.w_v) + torch.mm(g_qk, layer.w_qk)
            e_norm = e_layer.norm()
            fb_norm = fb.norm()
            max_fb = 0.5 * e_norm / max(damp, 1e-6)
            if fb_norm > max_fb and fb_norm > 0:
                fb = fb * (max_fb / (fb_norm + 1e-8))
            e_layer = alpha_w[l_idx] * e_readout + e_layer + damp * fb

        self.last_r_ent = min_r_ent
        g_emb.index_add_(0, idx.reshape(N), e_layer)
        self.grad_acc_emb.add_(g_emb)
        return loss, False

    @torch.no_grad()
    def optimizer_step(self, step, lr):
        retain = self.current_retain

        # Exponential Rev-Limiter Governors (0 extra decay below safe zone)
        emb_rms = self.tok_emb.pow(2).mean().sqrt().item()
        emb_extra_wd = min(5.0, math.expm1(12.0 * (emb_rms - CONFIG["EMB_RMS_LIMIT"]))) if emb_rms > CONFIG["EMB_RMS_LIMIT"] else 0.0
        res_extra_wd = min(5.0, math.expm1(0.30 * (self.last_x_rms - CONFIG["X_RMS_LIMIT"]))) if self.last_x_rms > CONFIG["X_RMS_LIMIT"] else 0.0

        self._apply_step(self.tok_emb, self.grad_acc_emb, self.m_emb, self.v_emb, step, lr, extra_decay=emb_extra_wd)
        self.grad_acc_emb.mul_(retain)

        self._apply_step(self.readout_alpha, self.grad_acc_ro, self.m_ro, self.v_ro, step, lr)
        self.grad_acc_ro.mul_(retain)

        kp = CONFIG["KP_RATE"]
        for layer in self.layers:
            self._apply_step(layer.w_qk, layer.grad_acc_qk, layer.m_qk, layer.v_qk, step, lr)
            self._apply_step(layer.w_v, layer.grad_acc_v, layer.m_v, layer.v_v, step, lr)
            self._apply_step(layer.w_o, layer.grad_acc_o, layer.m_o, layer.v_o, step, lr, extra_decay=res_extra_wd)
            self._apply_step(layer.w_conv, layer.grad_acc_cv, layer.m_cv, layer.v_cv, step, lr)
            self._apply_step(layer.w_conv_proj, layer.grad_acc_cp, layer.m_cp, layer.v_cp, step, lr, extra_decay=res_extra_wd)
            self._apply_step(layer.w_router, layer.grad_acc_rt, layer.m_rt, layer.v_rt, step, lr, extra_decay=0.4)
            self._apply_step(layer.w_gate_up, layer.grad_acc_gu, layer.m_gu, layer.v_gu, step, lr, extra_decay=0.5 * res_extra_wd)
            self._apply_step(layer.w_down, layer.grad_acc_dn, layer.m_dn, layer.v_dn, step, lr, extra_decay=res_extra_wd)

            layer.grad_acc_qk.mul_(retain)
            layer.grad_acc_v.mul_(retain)
            layer.grad_acc_o.mul_(retain)
            layer.grad_acc_cv.mul_(retain)
            layer.grad_acc_cp.mul_(retain)
            layer.grad_acc_rt.mul_(retain)
            layer.grad_acc_gu.mul_(retain)
            layer.grad_acc_dn.mul_(retain)

            if layer.layer_idx > 0:
                self._apply_step(layer.v_res_logit, layer.grad_acc_vr, layer.m_vr, layer.v_vr, step, lr)
                layer.grad_acc_vr.mul_(retain)

            layer.B_mlp.mul_(1.0 - kp).add_(layer.w_down, alpha=kp)
            layer.B_v.mul_(1.0 - kp).add_(layer.w_o, alpha=kp)
            layer.B_conv.mul_(1.0 - kp).add_(layer.w_conv_proj, alpha=kp)

    @torch.no_grad()
    def evaluate_logits(self, idx):
        x = F.embedding(idx, self.tok_emb)
        streams = [x]
        v0 = None
        for i, layer in enumerate(self.layers):
            x, _, v_raw_h = layer(x, train_mode=False, v0=v0)
            if i == 0:
                v0 = v_raw_h
            streams.append(x)
        alpha_w = F.softmax(self.readout_alpha, dim=0)
        x_out = sum(alpha_w[i] * streams[i] for i in range(len(streams)))
        rms_x = x_out.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        h_final = x_out.float() / rms_x
        return F.linear(h_final, self.tok_emb.float())

# ---------------- Training Helpers ----------------
def get_lr(tokens_seen):
    warmup = CONFIG["WARMUP_TOKENS"]
    if tokens_seen <= warmup:
        return CONFIG["LR_MAX"] * (tokens_seen / max(1, warmup))
    progress = min(1.0, (tokens_seen - warmup) / max(1, MAX_TOKENS - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return CONFIG["LR_MIN"] + (CONFIG["LR_MAX"] - CONFIG["LR_MIN"]) * cosine

def save_state(path, model, step, seen, best_owt, history, lr_scale=1.0):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "step": step,
        "seen": seen,
        "best_owt": best_owt,
        "history": list(history),
        "lr_scale": lr_scale,
    }, tmp)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    print(f"[warn: Windows locked {path}, kept {tmp}]", flush=True)

# ---------------- Main Loop ----------------
def main():
    owt_blocks = build_owt_val_blocks()
    wiki_blocks = build_wiki_val_blocks()

    stop = threading.Event()
    q = queue.Queue(maxsize=128)
    threading.Thread(target=worker, args=(q, stop), daemon=True).start()

    model = SparkV5().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    body_params = n_params - model.tok_emb.numel()

    step, seen, best_owt, lr_scale = 0, 0, 99.0, 1.0
    win_len = CONFIG["RET_WINDOW"]
    history = deque(maxlen=win_len)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=False)
        step = ckpt["step"]
        seen = ckpt["seen"]
        best_owt = ckpt.get("best_owt", 99.0)
        history = deque(ckpt.get("history", []), maxlen=win_len)
        lr_scale = ckpt.get("lr_scale", 1.0)
        log_line(f"Resumed from {CKPT_PATH} at step {step} ({seen / 1e6:.2f}M tok, best_owt {best_owt:.4f}, lr_scale {lr_scale:.2f})")

    log_line(f"SPARK v5 params: {n_params / 1e6:.1f}M ({body_params / 1e6:.1f}M body) | target: {MAX_TOKENS / 1e6:.0f}M tok | "
             f"save_dir: {SAVE_DIR} | device: {DEVICE} | autograd: OFF")

    @torch.no_grad()
    def evaluate(blocks):
        tot_loss, tot_count = 0.0, 0
        for ctx, tgt in blocks:
            ctx = ctx.to(DEVICE, non_blocking=True)
            tgt = tgt.to(DEVICE, non_blocking=True)
            logits = model.evaluate_logits(ctx)
            tot_loss += F.cross_entropy(logits.view(-1, VOCAB).float(),
                                        tgt).item() * tgt.size(0)
            tot_count += tgt.size(0)
        return tot_loss / tot_count

    if seen == 0:
        log_line(f"step     0 | tok     0.00M | owt {evaluate(owt_blocks):.4f} | wiki {evaluate(wiki_blocks):.4f}")

    next_print = ((seen // PRINT_TOKENS) + 1) * PRINT_TOKENS
    next_save = ((seen // SAVE_TOKENS) + 1) * SAVE_TOKENS
    run_loss, run_steps = 0.0, 0
    buf = torch.empty(0, dtype=torch.long)
    t0 = time.time()
    start_seen = seen

    need_per_micro = MICRO_BATCH * (MAX_SEQ_LEN + 1)

    try:
        while seen < MAX_TOKENS:
            step += 1
            accum_loss = 0.0
            skipped = False

            for _ in range(ACCUM_STEPS):
                while buf.numel() < need_per_micro:
                    buf = torch.cat([buf, q.get()])

                chunk = buf[:need_per_micro].view(MICRO_BATCH, MAX_SEQ_LEN + 1)
                buf = buf[need_per_micro:]
                ctx_t = chunk[:, :-1].to(DEVICE, non_blocking=True)
                tgt_t = chunk[:, 1:].to(DEVICE, non_blocking=True)

                loss, is_spike = model.forward_accumulate(ctx_t, targets=tgt_t, seen_tokens=seen)
                if is_spike:
                    skipped = True
                    break
                accum_loss += loss / ACCUM_STEPS

            lr = get_lr(seen) * lr_scale
            if not skipped:
                model.optimizer_step(step=step, lr=lr)
                run_loss += accum_loss
                run_steps += 1

            step_tokens = MICRO_BATCH * MAX_SEQ_LEN * ACCUM_STEPS
            seen += step_tokens

            if seen >= next_print or seen >= MAX_TOKENS:
                owt_val = evaluate(owt_blocks)
                wiki_val = evaluate(wiki_blocks)

                # Auto-Rollback Guard on Real Validation Collapse
                if os.path.exists(BEST_PATH) and owt_val > best_owt + CONFIG["ROLLBACK_DELTA"]:
                    bckpt = torch.load(BEST_PATH, map_location=DEVICE, weights_only=True)
                    model.load_state_dict(bckpt["model"], strict=False)
                    model.zero_grad_acc()
                    step = bckpt["step"]
                    seen = bckpt["seen"]
                    history = deque(bckpt.get("history", []), maxlen=win_len)
                    lr_scale *= 0.7
                    model.current_damp = max(0.03, model.current_damp * 0.7)
                    next_print = ((seen // PRINT_TOKENS) + 1) * PRINT_TOKENS
                    next_save = ((seen // SAVE_TOKENS) + 1) * SAVE_TOKENS
                    run_loss, run_steps = 0.0, 0
                    log_line(f"[COLLAPSE DETECTED owt={owt_val:.4f} > {best_owt:.4f}+{CONFIG['ROLLBACK_DELTA']} -> "
                             f"rolled back to {seen / 1e6:.2f}M tok | lr_scale={lr_scale:.3f} | damp={model.current_damp:.3f}]")
                    continue

                history.append(owt_val)

                # Easy-Config RET Curve Calculation
                if len(history) >= 3:
                    spread = max(history) - min(history)
                    avg_loss = sum(history) / len(history)

                    loss_span = max(0.1, CONFIG["RET_LOSS_START"] - CONFIG["RET_LOSS_END"])
                    p = max(0.0, min(1.0, (CONFIG["RET_LOSS_START"] - avg_loss) / loss_span))
                    ret_span = CONFIG["RET_MAX"] - CONFIG["RET_MIN"]
                    vol_boost = CONFIG["RET_VOLATILITY"] * min(0.5, max(0.0, spread - 0.05))

                    target_ret = CONFIG["RET_MIN"] + ret_span * (p ** CONFIG["RET_CURVE_POW"]) + vol_boost
                    model.current_retain = max(CONFIG["RET_MIN"], min(CONFIG["RET_MAX"], target_ret))

                    target_damp = 0.10 - (0.05 * min(0.3, max(0.0, spread - 0.05)))
                    model.current_damp = max(0.05, min(0.12, target_damp))

                best_tag = ""
                if owt_val < best_owt:
                    best_owt = owt_val
                    save_state(BEST_PATH, model, step, seen, best_owt, history, lr_scale=lr_scale)
                    best_tag = " [best]"

                emb_rms = model.tok_emb.pow(2).mean().sqrt().item()
                gn_max = model.gn_max_buf.item()
                model.gn_max_buf.zero_()
                tps = (seen - start_seen) / max(1e-6, time.time() - t0)
                avg_tr = run_loss / max(1, run_steps)

                log_line(f"step {step:>6} | tok {seen / 1e6:7.2f}M | "
                         f"train {avg_tr:.4f} | owt {owt_val:.4f} | wiki {wiki_val:.4f} | "
                         f"emb {emb_rms:.4f} x {model.last_x_rms:.2f} r_ent {model.last_r_ent:.2f} gn {gn_max:.2f} | "
                         f"lr {lr:.6f} | skp {model.spikes_skipped} | {tps:5.0f} tok/s{best_tag}")
                run_loss, run_steps = 0.0, 0
                next_print += PRINT_TOKENS

            if seen >= next_save or seen >= MAX_TOKENS:
                save_state(CKPT_PATH, model, step, seen, best_owt, history, lr_scale=lr_scale)
                log_line(f"[checkpoint saved -> {CKPT_PATH} at {seen / 1e6:.2f}M tok | best_owt {best_owt:.4f}]")
                next_save += SAVE_TOKENS

    except KeyboardInterrupt:
        save_state(CKPT_PATH, model, step, seen, best_owt, history, lr_scale=lr_scale)
        log_line(f"\nStopped & saved checkpoint -> {CKPT_PATH} at {seen / 1e6:.2f}M tok.")
    finally:
        stop.set()

if __name__ == "__main__":
    main()