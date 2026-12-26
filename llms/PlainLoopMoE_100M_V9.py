# --- START OF FILE PlainLoopMoE_100M_V9.py ---

import os, math, time, queue, threading, random, zlib, argparse, gc
import torch
import torch.nn as nn
import torch.nn.functional as F

import datasets
datasets.disable_caching()
from datasets import load_dataset
from transformers import AutoTokenizer

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import pyarrow as pa
    HAS_PA = True
except ImportError:
    HAS_PA = False

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

# ---------------- V9 Mixture of Expert Loops (Spring Sleeping Beauty) ----------------
MICRO_BATCH = 1
GRAD_ACCUM = 64              # 1 x 16 x 4096 = 65,536 tok/step
SEQ_LEN = 4096
MAX_TOKENS = 10_000_000_000  # High ceiling for overnight runs (LR is loss-driven, not MAX_TOKENS-driven)
PRINT_TOKENS = 5_000_000     # Milestone every 5M tokens
SAVE_LATEST_EVERY = 25_000_000
VAL_BATCHES = 128            # 128 x 4096 = 524,288 fixed OpenWebText val tokens
WIKI_VAL_BATCHES = 128       # 128 x 4096 = 524,288 fixed Wikipedia generalization tokens
SEED = 1337
CKPT_BEST = "plain_loop_moe_100m_v9_best.pt"
CKPT_LATEST = "plain_loop_moe_100m_v9_latest.pt"

CONFIG = {
    "DIM": 768,
    "N_HEADS": 12,
    "MLP_HIDDEN": 2304,
    "N_NORMAL_LAYERS": 7,           # Base trunk layers (~105.9M total params)
    "N_LOOP_EXPERTS": 5,            # 5 distinct expert routes
    "LOOP_COUNTS": [0, 1, 1, 1, 2], # E0: skip, E1-E3: 1x loop, E4: Turbo 2x loop
    "WEIGHT_DECAY": 0.1,
    "GRAD_CLIP": 1.0,
    "AUX_LOSS_COEFF": 0.05,         # Balances routing across the loop experts

    # ── V9: SPRING-WEIGHTED SLEEPING BEAUTY LR (10M-TOKEN INTERVAL) ─────────
    "WARMUP_TOKENS": 10_000_000,    # Smooth linear warmup over first 10M tokens
    "LR_UPDATE_EVERY": 10_000_000,  # Recalculate LR only once every 10M tokens
    "LR_START": 6.0e-4,             # Peak LR ceiling (calibrated for 65k tok/step @ seq_len=4096)
    "LR_FLOOR": 3.0e-5,             # Minimum LR safety floor
    "LR_EXPONENT": 1.15,            # Sleeping Beauty curve exponent
    "INITIAL_LOSS": 6.00,           # Calibrated post-warmup anchor (avoids burning LR too early)
    "LOSS_FLOOR": 2.60,             # Target loss floor for 100M OpenWebText
    "LOSS_SPRING": 0.25,            # Spring pull on smooth_loss (resists noisy 10M windows)
    "MAX_LOSS_STEP": 0.15,          # Max loss delta allowed per 10M update
    "LR_SPRING_DOWN": 0.35,         # Spring stiffness when LR moves down
    "LR_SPRING_UP": 0.12,           # Stiffer spring resisting upward LR bounces on bad spikes
    "MAX_LR_PCT": 0.12,             # Hard cap: LR changes <= ±12% per 10M update

    # Gumbel temperature annealed over 1B tokens (decoupled from MAX_TOKENS)
    "GUMBEL_ANNEAL_TOKENS": 1_000_000_000,
    "GUMBEL_START": 0.5,
    "GUMBEL_END": 0.1,
}

torch.manual_seed(SEED)
random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

tok = AutoTokenizer.from_pretrained("gpt2")
tok.model_max_length = 1_000_000
EOS = tok.eos_token_id
VOCAB = len(tok)
LOAD_LOCK = threading.Lock()

def get_process_ram_gb():
    return psutil.Process().memory_info().rss / (1024 ** 3) if HAS_PSUTIL else 0.0

def atomic_save(obj, path):
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)

def load_openwebtext():
    try:
        return load_dataset("Skylion007/openwebtext", split="train", streaming=True)
    except Exception:
        return load_dataset("Skylion007/openwebtext", revision="refs/convert/parquet", split="train", streaming=True)

def load_wiki():
    try:
        ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        return ds.shuffle(seed=SEED + 2026, buffer_size=256)
    except Exception:
        return load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", streaming=True)

def is_val(txt):
    return zlib.crc32(txt.encode("utf-8", "ignore")) % 20 == 0

def doc_worker(q, stop, val_only=False, stream_seed=SEED):
    wtok = AutoTokenizer.from_pretrained("gpt2")
    wtok.model_max_length = 1_000_000
    epoch = 0
    while not stop.is_set():
        epoch += 1
        try:
            with LOAD_LOCK:
                ds = load_openwebtext()
                if not val_only:
                    ds = ds.shuffle(seed=stream_seed + epoch * 17, buffer_size=32)
            for row in ds:
                if stop.is_set():
                    return
                txt = (row.get("text") or "").strip()
                if len(txt) <= 80 or (is_val(txt) != val_only):
                    continue
                ids = torch.tensor(wtok.encode(txt) + [EOS], dtype=torch.long)
                while not stop.is_set():
                    try:
                        q.put(ids, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception:
            if stop.is_set():
                return
            time.sleep(2)

class BatchStream:
    def __init__(self, batch_size, seq_len, doc_q):
        self.b = batch_size
        self.t = seq_len + 1
        self.q = doc_q
        self.buf = []

    def next_batch(self):
        needed = self.b * self.t
        while sum(x.numel() for x in self.buf) < needed:
            self.buf.append(self.q.get())
        flat = torch.cat(self.buf)
        batch = flat[:needed].view(self.b, self.t)
        rem = flat[needed:]
        self.buf = [rem] if rem.numel() > 0 else []
        return batch[:, :-1], batch[:, 1:]

def cache_fixed_val_batches(label, loader_fn, n_batches, batch_size, seq_len, filter_fn=None):
    print(f"📦 Caching {n_batches} fixed {label} val batches ({n_batches * batch_size * seq_len:,} tokens)...")
    batches = []
    buf = []
    needed = batch_size * (seq_len + 1)

    for attempt in range(3):
        try:
            ds = loader_fn()
            for row in ds:
                txt = (row.get("text") or "").strip()
                if len(txt) <= 80:
                    continue
                if filter_fn is not None and not filter_fn(txt):
                    continue
                ids = torch.tensor(tok.encode(txt) + [EOS], dtype=torch.long)
                buf.append(ids)

                while sum(x.numel() for x in buf) >= needed:
                    flat = torch.cat(buf)
                    b = flat[:needed].view(batch_size, seq_len + 1)
                    rem = flat[needed:]
                    buf = [rem] if rem.numel() > 0 else []
                    batches.append((b[:, :-1].clone(), b[:, 1:].clone()))
                    if len(batches) % 32 == 0 or len(batches) == n_batches:
                        print(f"   [{label}] {len(batches)}/{n_batches} batches ready", flush=True)
                    if len(batches) >= n_batches:
                        return batches
            break
        except Exception as e:
            print(f"   ⚠️ [{label}] load attempt {attempt + 1} failed: {e}")
            time.sleep(2)

    return batches

# ---------------- Architecture ----------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(norm + self.eps).to(x.dtype)) * self.weight.to(x.dtype)

def qk_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)

def precompute_rope(dim, max_seq_len, base=10000.0, device=DEVICE):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

class SwiGLUMLP(nn.Module):
    def __init__(self, dim, mlp_hidden):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.w_gate_up = nn.Linear(dim, 2 * mlp_hidden, bias=False)
        self.w_down = nn.Linear(mlp_hidden, dim, bias=False)
        nn.init.zeros_(self.w_down.weight)

    def forward(self, x):
        h = self.norm(x)
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.w_down(F.silu(g) * u)

class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, mlp_hidden):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        q = qk_norm(q)
        k = qk_norm(k)

        q = apply_rope(q.transpose(1, 2), cos, sin).contiguous()
        k = apply_rope(k.transpose(1, 2), cos, sin).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        x = self.mlp(x)
        return x

class MixtureOfExpertLoops(nn.Module):
    def __init__(self, dim, n_heads, mlp_hidden, n_experts=5, loop_counts=[0, 1, 1, 1, 2]):
        super().__init__()
        self.n_experts = n_experts
        self.loop_counts = loop_counts
        self.max_loops = max(loop_counts)

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

        self.expert_mlps = nn.ModuleList([
            SwiGLUMLP(dim, mlp_hidden) for _ in range(n_experts)
        ])

        self.router = nn.Linear(dim, n_experts, bias=False)

    def _shared_attention(self, x, cos, sin):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        q = qk_norm(q)
        k = qk_norm(k)

        q = apply_rope(q.transpose(1, 2), cos, sin).contiguous()
        k = apply_rope(k.transpose(1, 2), cos, sin).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))

    def forward(self, x, cos, sin, gumbel_temp=0.5):
        B, T, D = x.shape

        x_post_attn = self._shared_attention(x, cos, sin)

        router_logits = self.router(x_post_attn)
        probs = F.softmax(router_logits.float(), dim=-1)

        if self.training:
            gumbel = -torch.empty_like(router_logits).exponential_().log()
            scores = router_logits + gumbel * gumbel_temp
        else:
            scores = router_logits

        top1_expert = torch.argmax(scores, dim=-1)
        flat_top1 = top1_expert.view(-1)
        flat_x = x_post_attn.view(-1, D)

        flat_out_1 = flat_x.clone()
        for exp_id in range(self.n_experts):
            if self.loop_counts[exp_id] >= 1:
                mask = (flat_top1 == exp_id)
                if mask.any():
                    flat_out_1[mask] = self.expert_mlps[exp_id](flat_x[mask])

        if self.max_loops > 1:
            cur_seq = flat_out_1.view(B, T, D)
            cur_seq_attn = self._shared_attention(cur_seq, cos, sin)
            flat_seq_attn = cur_seq_attn.view(-1, D)

            flat_out_2 = flat_out_1.clone()
            for exp_id in range(self.n_experts):
                if self.loop_counts[exp_id] >= 2:
                    mask = (flat_top1 == exp_id)
                    if mask.any():
                        flat_out_2[mask] = self.expert_mlps[exp_id](flat_seq_attn[mask])
            flat_out = flat_out_2
        else:
            flat_out = flat_out_1

        flat_probs = probs.view(-1, self.n_experts).to(x.dtype)
        gate_weights = torch.gather(flat_probs, 1, flat_top1.unsqueeze(-1))
        ste_weight = 1.0 + gate_weights - gate_weights.detach()
        x_final = flat_x + ste_weight * (flat_out - flat_x)
        x_final = x_final.view(B, T, D)

        exp_freq = torch.bincount(flat_top1, minlength=self.n_experts).float() / flat_top1.numel()
        exp_prob_mean = probs.mean(dim=[0, 1])
        aux_loss = CONFIG["AUX_LOSS_COEFF"] * self.n_experts * torch.sum(exp_freq * exp_prob_mean)

        return x_final, aux_loss, top1_expert

class PlainLoopMoELLM(nn.Module):
    def __init__(self):
        super().__init__()
        D = CONFIG["DIM"]
        H = CONFIG["N_HEADS"]
        M = CONFIG["MLP_HIDDEN"]

        self.tok_emb = nn.Embedding(VOCAB, D)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.normal_layers = nn.ModuleList([
            TransformerBlock(D, H, M) for _ in range(CONFIG["N_NORMAL_LAYERS"])
        ])

        self.moe_loop = MixtureOfExpertLoops(
            D, H, M,
            n_experts=CONFIG["N_LOOP_EXPERTS"],
            loop_counts=CONFIG["LOOP_COUNTS"]
        )

        self.norm_out = RMSNorm(D)
        self.lm_head = nn.Linear(D, VOCAB, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(D // H, SEQ_LEN * 2)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx, targets=None, gumbel_temp=0.5):
        x = self.tok_emb(idx)

        for layer in self.normal_layers:
            x = layer(x, self.rope_cos, self.rope_sin)

        x, aux_loss, expert_choices = self.moe_loop(x, self.rope_cos, self.rope_sin, gumbel_temp=gumbel_temp)

        logits = self.lm_head(self.norm_out(x))
        logits = 30.0 * torch.tanh(logits / 30.0)

        if targets is None:
            return logits, expert_choices

        ce_loss = F.cross_entropy(logits.view(-1, VOCAB), targets.reshape(-1))
        total_loss = ce_loss + aux_loss

        return total_loss, ce_loss.detach(), expert_choices

# ── V9: SPRING-WEIGHTED SLEEPING BEAUTY LR CONTROLLER ─────────────────────────
class SpringSleepingBeautyLR:
    def __init__(self, cfg, initial_seen=0):
        self.lr_start = cfg["LR_START"]
        self.lr_floor = cfg["LR_FLOOR"]
        self.lr_exp = cfg["LR_EXPONENT"]
        self.initial_loss = cfg["INITIAL_LOSS"]
        self.loss_floor = cfg["LOSS_FLOOR"]
        self.warmup_tokens = cfg["WARMUP_TOKENS"]
        self.update_every = cfg["LR_UPDATE_EVERY"]
        self.loss_spring = cfg["LOSS_SPRING"]
        self.max_loss_step = cfg["MAX_LOSS_STEP"]
        self.lr_spring_down = cfg["LR_SPRING_DOWN"]
        self.lr_spring_up = cfg["LR_SPRING_UP"]
        self.max_lr_pct = cfg["MAX_LR_PCT"]

        self.smooth_loss = None
        self.current_lr = self.lr_start
        self.win_loss_sum = 0.0
        self.win_steps = 0
        self.next_update_tok = max(
            self.warmup_tokens + self.update_every,
            ((initial_seen // self.update_every) + 1) * self.update_every
        )

    def _sb_target(self, loss):
        headroom = (loss - self.loss_floor) / max(1e-6, self.initial_loss - self.loss_floor)
        headroom = max(0.0, min(1.0, headroom))
        target = self.lr_start * (headroom ** self.lr_exp)
        return max(self.lr_floor, min(self.lr_start, target))

    def get_lr(self, seen_tokens, step_toks):
        if seen_tokens < self.warmup_tokens:
            progress = min(1.0, (seen_tokens + step_toks) / max(1, self.warmup_tokens))
            return self.lr_start * progress
        return self.current_lr

    def record_step(self, step_loss, new_seen_tokens):
        if new_seen_tokens <= self.warmup_tokens:
            return False

        self.win_loss_sum += step_loss
        self.win_steps += 1

        if new_seen_tokens >= self.next_update_tok:
            win_avg = self.win_loss_sum / max(1, self.win_steps)
            self.win_loss_sum = 0.0
            self.win_steps = 0
            while self.next_update_tok <= new_seen_tokens:
                self.next_update_tok += self.update_every

            if self.smooth_loss is None:
                self.smooth_loss = win_avg
            else:
                delta_l = win_avg - self.smooth_loss
                delta_l = max(-self.max_loss_step, min(self.max_loss_step, delta_l))
                self.smooth_loss += self.loss_spring * delta_l

            raw_target = self._sb_target(self.smooth_loss)

            diff = raw_target - self.current_lr
            spring_k = self.lr_spring_down if diff <= 0.0 else self.lr_spring_up
            delta_lr = diff * spring_k
            max_move = self.current_lr * self.max_lr_pct
            delta_lr = max(-max_move, min(max_move, delta_lr))
            self.current_lr = max(self.lr_floor, min(self.lr_start, self.current_lr + delta_lr))
            return True

        return False

    def init_from_loss(self, est_loss, seen_tokens):
        self.smooth_loss = est_loss
        self.current_lr = self._sb_target(est_loss)
        self.win_loss_sum = 0.0
        self.win_steps = 0
        self.next_update_tok = max(
            self.warmup_tokens + self.update_every,
            ((seen_tokens // self.update_every) + 1) * self.update_every
        )

    def state_dict(self):
        return {
            "smooth_loss": self.smooth_loss,
            "current_lr": self.current_lr,
            "win_loss_sum": self.win_loss_sum,
            "win_steps": self.win_steps,
            "next_update_tok": self.next_update_tok,
        }

    def load_state_dict(self, d):
        self.smooth_loss = d.get("smooth_loss", self.smooth_loss)
        self.current_lr = d.get("current_lr", self.current_lr)
        self.win_loss_sum = d.get("win_loss_sum", 0.0)
        self.win_steps = d.get("win_steps", 0)
        self.next_update_tok = d.get("next_update_tok", self.next_update_tok)

def get_gumbel_temp(seen_tokens):
    progress = min(1.0, max(0.0, seen_tokens / CONFIG["GUMBEL_ANNEAL_TOKENS"]))
    return CONFIG["GUMBEL_START"] + progress * (CONFIG["GUMBEL_END"] - CONFIG["GUMBEL_START"])

def format_expert_hist(counts, total):
    pcts = [100.0 * c / max(1, total) for c in counts]
    return " | ".join([f"E{i}({CONFIG['LOOP_COUNTS'][i]}x): {pcts[i]:.1f}%" for i in range(len(pcts))])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--fresh", action="store_true", help="Force starting from scratch")
    args = parser.parse_args()

    model = PlainLoopMoELLM().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    seen, best_val = 0, float("inf")
    resume_candidate = args.resume
    if not args.fresh and not resume_candidate:
        for c in [
            CKPT_LATEST,
            CKPT_BEST,
            "plain_loop_moe_100m_1b_v8_latest.pt",
            "plain_loop_moe_100m_1b_v8_best.pt",
        ]:
            if os.path.isfile(c):
                resume_candidate = c
                break

    decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": CONFIG["WEIGHT_DECAY"]},
         {"params": nodecay_p, "weight_decay": 0.0}],
        lr=CONFIG["LR_START"], betas=(0.9, 0.95), eps=1e-8
    )

    lr_sched = SpringSleepingBeautyLR(CONFIG, initial_seen=0)
    resumed_from_legacy_v8 = False

    if resume_candidate and os.path.isfile(resume_candidate) and not args.fresh:
        ck = torch.load(resume_candidate, map_location=DEVICE, weights_only=False)
        state_dict = ck.get("model", ck)
        model_dict = model.state_dict()
        filtered_state = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model.load_state_dict(filtered_state, strict=False)

        if isinstance(ck, dict) and "optimizer" in ck:
            try:
                opt.load_state_dict(ck["optimizer"])
                print("   [STATE] Restored AdamW momentum buffers")
            except Exception:
                print("   [STATE] Starting fresh AdamW state")

        seen = ck.get("seen", 0) if isinstance(ck, dict) else 0
        best_val = ck.get("best_val", float("inf")) if isinstance(ck, dict) else float("inf")

        if isinstance(ck, dict) and "lr_state" in ck:
            lr_sched.load_state_dict(ck["lr_state"])
            print(f"   [STATE] Restored V9 Spring LR (lr={lr_sched.current_lr:.6f}, smooth_loss={lr_sched.smooth_loss})")
        else:
            resumed_from_legacy_v8 = True
            est_l = best_val if 3.0 <= best_val <= 8.0 else 4.0
            lr_sched.init_from_loss(est_l, seen)
            print(f"   [STATE] Migrated V8 checkpoint -> V9 Spring LR (init_lr={lr_sched.current_lr:.6f})")

        print(f"\n✅ RESUMED: {resume_candidate} @ {seen/1e6:.2f}M tokens (best_val={best_val:.4f})\n")
    else:
        print("\n🚀 STARTING FRESH V9 RUN (MoE-Loops + 10M-Interval Spring LR + Dual OWT/Wiki Val)\n")

    # Cache both fixed validation sets once at startup (~16.8 MB total in CPU RAM)
    cached_owt_batches = cache_fixed_val_batches(
        "OpenWebText", load_openwebtext, VAL_BATCHES, MICRO_BATCH, SEQ_LEN, filter_fn=is_val
    )
    cached_wiki_batches = cache_fixed_val_batches(
        "Wikipedia", load_wiki, WIKI_VAL_BATCHES, MICRO_BATCH, SEQ_LEN, filter_fn=None
    )

    stop = threading.Event()
    train_q = queue.Queue(maxsize=16)
    threading.Thread(target=doc_worker, args=(train_q, stop, False, SEED), daemon=True).start()
    train_stream = BatchStream(MICRO_BATCH, SEQ_LEN, train_q)

    @torch.no_grad()
    def eval_dataset(batches, current_gumbel_temp):
        if not batches:
            return float("nan"), [0] * CONFIG["N_LOOP_EXPERTS"]
        model.eval()
        tot_loss = 0.0
        counts = [0] * CONFIG["N_LOOP_EXPERTS"]
        for vx, vy in batches:
            vx, vy = vx.to(DEVICE, non_blocking=True), vy.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                _, ce, exp_used = model(vx, vy, gumbel_temp=current_gumbel_temp)
            tot_loss += ce.item()
            bc = torch.bincount(exp_used.reshape(-1), minlength=CONFIG["N_LOOP_EXPERTS"])
            for i in range(CONFIG["N_LOOP_EXPERTS"]):
                counts[i] += int(bc[i].item())
        model.train()
        return tot_loss / len(batches), counts

    if resumed_from_legacy_v8 and cached_owt_batches:
        init_owt_l, _ = eval_dataset(cached_owt_batches, get_gumbel_temp(seen))
        init_wiki_l, _ = eval_dataset(cached_wiki_batches, get_gumbel_temp(seen))
        best_val = init_owt_l
        if seen > CONFIG["WARMUP_TOKENS"]:
            lr_sched.init_from_loss(init_owt_l, seen)
        print(f"📏 Fixed-val baseline for migrated V8: owt_val={init_owt_l:.4f} | wiki_val={init_wiki_l:.4f} | lr={lr_sched.current_lr:.6f}\n")

    next_print = ((seen // PRINT_TOKENS) + 1) * PRINT_TOKENS
    next_latest = ((seen // SAVE_LATEST_EVERY) + 1) * SAVE_LATEST_EVERY
    run_loss = run_steps = 0
    loop_counts = [0] * CONFIG["N_LOOP_EXPERTS"]

    window_tokens_start = seen
    window_time_start = time.time()
    step = 0
    live_tps = 0.0
    step_toks = MICRO_BATCH * GRAD_ACCUM * SEQ_LEN

    print(f"⚡ V9 MoE-Loops LLM | Params: {n_params:.1f}M | SeqLen: {SEQ_LEN} | Device: {DEVICE} ({AMP_DTYPE})")
    print(f"⚡ Batch Setup: Micro={MICRO_BATCH}, Accum={GRAD_ACCUM} -> {step_toks:,} tok/step")
    print(f"⚡ Val Setup: {len(cached_owt_batches)} OWT batches + {len(cached_wiki_batches)} Wiki batches (fixed)")
    print(f"⚡ Spring Sleeping Beauty LR: [{CONFIG['LR_FLOOR']}, {CONFIG['LR_START']}] | Update every {CONFIG['LR_UPDATE_EVERY']/1e6:.0f}M tok\n")

    def make_ckpt():
        return {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "lr_state": lr_sched.state_dict(),
            "seen": seen,
            "best_val": best_val,
        }

    try:
        while seen < MAX_TOKENS:
            step_t0 = time.time()
            step += 1

            lr = lr_sched.get_lr(seen, step_toks)
            g_temp = get_gumbel_temp(seen)
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_ce = 0.0
            for _ in range(GRAD_ACCUM):
                x, y = train_stream.next_batch()
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
                    loss, ce_loss, exp_used = model(x, y, gumbel_temp=g_temp)
                    loss = loss / GRAD_ACCUM
                loss.backward()
                step_ce += ce_loss.item() / GRAD_ACCUM

                bc = torch.bincount(exp_used.detach().reshape(-1), minlength=CONFIG["N_LOOP_EXPERTS"])
                for i in range(CONFIG["N_LOOP_EXPERTS"]):
                    loop_counts[i] += int(bc[i].item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["GRAD_CLIP"])
            opt.step()

            seen += step_toks
            run_loss += step_ce
            run_steps += 1

            lr_updated = lr_sched.record_step(step_ce, seen)

            dt = max(1e-5, time.time() - step_t0)
            inst_tps = step_toks / dt
            live_tps = inst_tps if live_tps == 0.0 else (0.95 * live_tps + 0.05 * inst_tps)

            if step % 2 == 0 and seen < next_print:
                hist_str = format_expert_hist(loop_counts, sum(loop_counts))
                print(f"\r⚡ tok: {seen/1e6:7.2f}M/{MAX_TOKENS/1e6:.0f}M | loss: {run_loss/run_steps:6.4f} | "
                      f"lr: {lr_sched.get_lr(seen, 0):.6f} | speed: {live_tps/1e3:5.1f}k tok/s | [{hist_str}] ",
                      end="", flush=True)

            if lr_updated:
                print(f"\r\033[K🌸 [10M LR UPDATE] tok {seen/1e6:7.2f}M | smooth_loss {lr_sched.smooth_loss:.4f} -> lr {lr_sched.current_lr:.6f}",
                      flush=True)

            if seen >= next_print or seen >= MAX_TOKENS:
                tr_l = run_loss / max(1, run_steps)
                owt_l, owt_counts = eval_dataset(cached_owt_batches, g_temp)
                wiki_l, _ = eval_dataset(cached_wiki_batches, g_temp)

                window_dt = max(1e-6, time.time() - window_time_start)
                window_toks = seen - window_tokens_start
                actual_interval_tps = window_toks / window_dt

                hist_str = format_expert_hist(owt_counts, sum(owt_counts))
                cur_lr_disp = lr_sched.get_lr(seen, 0)
                s_loss_str = f"{lr_sched.smooth_loss:.4f}" if lr_sched.smooth_loss is not None else "warmup"

                print(f"\r\033[K🌟 [5M] tok {seen/1e6:7.2f}M | train {tr_l:.4f} | owt_val {owt_l:.4f} | wiki_val {wiki_l:.4f} | "
                      f"Val Experts: [{hist_str}] | lr: {cur_lr_disp:.6f} (s_loss:{s_loss_str}) | {actual_interval_tps/1e3:5.1f}k tok/s",
                      flush=True)

                if owt_l < best_val:
                    best_val = owt_l
                    atomic_save(make_ckpt(), CKPT_BEST)
                    print(f"   [SAVED BEST] {CKPT_BEST} owt_val={best_val:.4f} (wiki_val={wiki_l:.4f})", flush=True)

                if seen >= next_latest:
                    atomic_save(make_ckpt(), CKPT_LATEST)
                    while next_latest <= seen:
                        next_latest += SAVE_LATEST_EVERY

                run_loss = run_steps = 0
                loop_counts = [0] * CONFIG["N_LOOP_EXPERTS"]
                window_tokens_start = seen
                window_time_start = time.time()

                while next_print <= seen:
                    next_print += PRINT_TOKENS
                gc.collect()
                if HAS_PA:
                    pa.default_memory_pool().release_unused()

    except KeyboardInterrupt:
        print("\nTraining paused. Saving checkpoint with optimizer & LR state...")
        atomic_save(make_ckpt(), CKPT_LATEST)
    finally:
        stop.set()

if __name__ == "__main__":
    main()