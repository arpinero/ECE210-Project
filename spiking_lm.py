#!/usr/bin/env python3
"""
Scaling Parallel Spiking Language Models on WikiText-2.

Single-file library plus single-run CLI for the ECE 210 project.

Models (all share one BPE tokenizer and a Pre-LayerNorm residual scaffold):
  transformer : causal self-attention baseline
  gru         : sequential gated recurrent baseline
  stateleaky  : reset-free LIF, kernel h_k = beta^k, parallel via FFT convolution
  complex     : ComplexStateLeaky, kernel h_k = beta^k cos(omega k)
  secondorder : SecondOrderStateLeaky, kernel h = h_alpha * h_beta, with modes
                dual    -> spike both u_t and v_t, concatenate [s_u ; s_v]
                single  -> spike only v_t
                cascade -> u_t -> spike -> second filter -> v_t -> spike

Usage examples:
  python spiking_lm.py --selftest
  python spiking_lm.py --model stateleaky --size small --seq_len 512 --seed 0
  python spiking_lm.py --model secondorder --so_mode dual --size small
  python spiking_lm.py --model complex --omega_init zero      # reduces to StateLeaky
  python spiking_lm.py --data synthetic --model gru --size tiny --max_tokens 2000000
"""
import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass, replace, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

E_AC_PJ = 0.9   # 45 nm CMOS accumulate, Horowitz (ISSCC 2014)
E_MAC_PJ = 4.6  # 45 nm CMOS multiply-accumulate

SIZES = {
    "tiny": dict(layers=4, width=128, heads=4),
    "small": dict(layers=6, width=256, heads=8),
    "medium": dict(layers=8, width=384, heads=6),
}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Cfg:
    model: str = "stateleaky"
    vocab: int = 8192
    layers: int = 6
    width: int = 256
    heads: int = 8
    ffn: int = 1024
    seq_len: int = 512
    dropout: float = 0.1
    so_mode: str = "dual"        # secondorder: dual | single | cascade
    omega_init: str = "log"      # complex: log | uniform | zero
    theta: float = 1.0           # firing threshold
    sg_k: float = 25.0           # fast-sigmoid surrogate sharpness


# --------------------------------------------------------------------------- #
# Spiking primitives
# --------------------------------------------------------------------------- #
class SpikeFn(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid surrogate gradient 1/(1+k|x|)^2 backward."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1.0 + ctx.k * x.abs()) ** 2, None


class Spike(nn.Module):
    """Threshold layer with optional firing-rate tracking."""

    def __init__(self, theta=1.0, k=25.0):
        super().__init__()
        self.theta, self.k = theta, k
        self.track = False
        self.n_spk, self.n_tot = 0.0, 0.0

    def reset_stats(self):
        self.n_spk, self.n_tot = 0.0, 0.0

    def forward(self, v):
        s = SpikeFn.apply(v.float() - self.theta, self.k)
        if self.track:
            self.n_spk += s.detach().sum().item()
            self.n_tot += s.numel()
        return s

    def rate(self):
        return self.n_spk / self.n_tot if self.n_tot > 0 else 0.0


def init_logit(C, tau_min, tau_max):
    """Logit of beta = exp(-1/tau) with tau log-spaced over channels."""
    tau = torch.exp(torch.linspace(math.log(tau_min), math.log(tau_max), C))
    beta = torch.exp(-1.0 / tau)
    return torch.log(beta / (1.0 - beta))


def real_kernel(log_beta, T):
    """h_k = beta^k for k = 0..T-1, shape (C, T)."""
    k = torch.arange(T, device=log_beta.device, dtype=log_beta.dtype)
    return torch.exp(k[None, :] * log_beta[:, None])


def complex_kernel(log_beta, omega, T):
    """h_k = Re(lambda^k) = beta^k cos(omega k)."""
    k = torch.arange(T, device=log_beta.device, dtype=log_beta.dtype)
    return torch.exp(k[None, :] * log_beta[:, None]) * torch.cos(omega[:, None] * k[None, :])


def second_order_kernel(log_a, log_b, T):
    """h = h_alpha * h_beta = (alpha^{k+1} - beta^{k+1}) / (alpha - beta); limit (k+1) beta^k."""
    k = torch.arange(T, device=log_a.device, dtype=log_a.dtype)
    k1 = k + 1.0
    a, b = log_a.exp(), log_b.exp()
    d = a - b
    small = d.abs() < 1e-3
    d_safe = torch.where(small, torch.ones_like(d), d)
    general = (torch.exp(k1[None, :] * log_a[:, None]) - torch.exp(k1[None, :] * log_b[:, None])) / d_safe[:, None]
    limit = k1[None, :] * torch.exp(k[None, :] * log_b[:, None])
    return torch.where(small[:, None], limit, general)


def causal_conv(x, h):
    """Causal depthwise convolution along time via FFT. x: (B,T,C), h: (C,T) -> (B,T,C)."""
    B, T, C = x.shape
    dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    n = 1 << (2 * T - 1).bit_length()  # >= 2T-1, so no circular wrap-around
    X = torch.fft.rfft(x.to(dt).transpose(1, 2), n=n)
    H = torch.fft.rfft(h.to(dt), n=n)
    y = torch.fft.irfft(X * H[None], n=n)[..., :T]
    return y.transpose(1, 2)


# --------------------------------------------------------------------------- #
# Sequence mixers
# --------------------------------------------------------------------------- #
class AttnMixer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg.width
        self.h, self.p = cfg.heads, cfg.dropout
        self.qkv = nn.Linear(C, 3 * C)
        self.out = nn.Linear(C, C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, C))

    def ops(self, T):
        C = self.out.in_features
        return 4 * C * C + T * C, 0.0  # (MAC, AC) per token; causal attention averages T/2 context


class GRUMixer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.rnn = nn.GRU(cfg.width, cfg.width, batch_first=True)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):  # cuDNN GRU in fp32/TF32
            y, _ = self.rnn(x.float())
        return y

    def ops(self, T):
        C = self.rnn.hidden_size
        return 6 * C * C, 0.0


class SpikingMixer(nn.Module):
    """Linear in-projection -> parallel linear state(s) -> threshold -> W_mix."""

    def __init__(self, cfg):
        super().__init__()
        C, T = cfg.width, cfg.seq_len
        self.kind, self.mode, self.C = cfg.model, cfg.so_mode, C
        tau_max = float(min(max(T, 16), 512))
        self.inp = nn.Linear(C, C)
        self.bh = nn.Parameter(init_logit(C, 2.0, tau_max))
        if self.kind == "complex":
            if cfg.omega_init == "zero":
                w = torch.zeros(C)
            elif cfg.omega_init == "uniform":
                w = torch.rand(C) * math.pi
            else:  # log-spaced: periods from 2 steps up to T steps
                w = torch.exp(torch.linspace(math.log(2 * math.pi / tau_max), math.log(math.pi), C))
            self.omega = nn.Parameter(w)
        if self.kind == "secondorder":
            self.ah = nn.Parameter(init_logit(C, 1.5, 16.0))
        n_state = 2 if (self.kind == "secondorder" and self.mode == "dual") else 1
        self.spike_u = Spike(cfg.theta, cfg.sg_k)
        self.spike_v = Spike(cfg.theta, cfg.sg_k)
        self.out = nn.Linear(C * n_state, C)  # W_mix in R^{C x nC}

    def states(self, I):
        """Pre-threshold state(s) (u, v) for non-cascade variants. u is None for first-order."""
        T = I.shape[1]
        lb = F.logsigmoid(self.bh)
        if self.kind == "stateleaky":
            return None, causal_conv(I, real_kernel(lb, T))
        if self.kind == "complex":
            return None, causal_conv(I, complex_kernel(lb, self.omega, T))
        la = F.logsigmoid(self.ah)
        u = causal_conv(I, real_kernel(la, T))
        v = causal_conv(I, second_order_kernel(la, lb, T))
        return u, v

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            I = self.inp(x.float())
            if self.kind == "secondorder" and self.mode == "cascade":
                T = I.shape[1]
                u = causal_conv(I, real_kernel(F.logsigmoid(self.ah), T))
                su = self.spike_u(u)
                v = causal_conv(su, real_kernel(F.logsigmoid(self.bh), T))
                s = self.spike_v(v)
            else:
                u, v = self.states(I)
                s = self.spike_v(v)
                if self.kind == "secondorder" and self.mode == "dual":
                    s = torch.cat([self.spike_u(u), s], dim=-1)
            return self.out(s)

    def spiking_layers(self):
        return [self.spike_v] + ([self.spike_u] if (self.kind == "secondorder" and self.mode != "single") else [])

    def ops(self, T):
        C = self.C
        mac = C * C + {"stateleaky": C, "complex": 4 * C, "secondorder": 2 * C}[self.kind]
        if self.kind == "secondorder" and self.mode == "dual":
            ac = (self.spike_u.rate() + self.spike_v.rate()) * C * C
        else:
            ac = self.spike_v.rate() * C * C
        if self.kind == "secondorder" and self.mode == "cascade":
            ac += self.spike_u.rate() * C  # intermediate spikes accumulate into the second state
        return mac, ac


# --------------------------------------------------------------------------- #
# Block and language model
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg.width
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.mixer = {"transformer": AttnMixer, "gru": GRUMixer}.get(cfg.model, SpikingMixer)(cfg)
        self.ffn = nn.Sequential(nn.Linear(C, cfg.ffn), nn.GELU(), nn.Linear(cfg.ffn, C))
        self.drop = nn.Dropout(cfg.dropout)
        self.C, self.f = C, cfg.ffn

    def forward(self, x):
        x = x + self.drop(self.mixer(self.ln1(x)))
        return x + self.drop(self.ffn(self.ln2(x)))

    def ops(self, T):
        mac, ac = self.mixer.ops(T)
        return mac + 2 * self.C * self.f, ac


class LM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        C = cfg.width
        self.tok = nn.Embedding(cfg.vocab, C)
        self.pos = nn.Embedding(cfg.seq_len, C) if cfg.model == "transformer" else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.ln_f = nn.LayerNorm(C)
        self.head = nn.Linear(C, cfg.vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        nn.init.normal_(self.tok.weight, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(idx.shape[1], device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))

    def spike_layers(self):
        out = []
        for b in self.blocks:
            if isinstance(b.mixer, SpikingMixer):
                out += b.mixer.spiking_layers()
        return out

    def set_tracking(self, on):
        for s in self.spike_layers():
            s.track = on
            if on:
                s.reset_stats()

    def firing_rate(self):
        layers = self.spike_layers()
        tot = sum(s.n_tot for s in layers)
        return sum(s.n_spk for s in layers) / tot if tot > 0 else float("nan")

    def energy_per_token(self, T):
        """First-order operation-counting estimate (ignores memory traffic and state updates' data movement)."""
        mac = ac = 0.0
        for b in self.blocks:
            m, a = b.ops(T)
            mac, ac = mac + m, ac + a
        mac += self.cfg.width * self.cfg.vocab  # output head (dense)
        return dict(mac=mac, ac=ac, energy_nJ=(ac * E_AC_PJ + mac * E_MAC_PJ) / 1000.0)


# --------------------------------------------------------------------------- #
# Parameter matching
# --------------------------------------------------------------------------- #
def n_params(cfg):
    return sum(p.numel() for p in LM(cfg).parameters())


def match_ffn(cfg, target):
    """Parameters are linear in the FFN width, so solve for it from two cheap builds."""
    p1, p2 = n_params(replace(cfg, ffn=1)), n_params(replace(cfg, ffn=2))
    slope = p2 - p1
    f0 = int(round((target - p1) / slope)) + 1
    cands = [max(8, f0 + d) for d in (-1, 0, 1)]
    return min(cands, key=lambda f: abs(p1 + (f - 1) * slope - target))


def build_cfg(args):
    base = dict(SIZES.get(args.size, SIZES["small"]))
    if args.layers:
        base["layers"] = args.layers
    if args.width:
        base["width"] = args.width
    if args.heads:
        base["heads"] = args.heads
    cfg = Cfg(model=args.model, vocab=args.vocab_actual, seq_len=args.seq_len, dropout=args.dropout,
              so_mode=args.so_mode, omega_init=args.omega_init, theta=args.theta, sg_k=args.sg_k, **base)
    ref = replace(cfg, model="transformer", ffn=4 * cfg.width)  # reference scaffold
    target = n_params(ref)
    cfg = replace(cfg, ffn=4 * cfg.width if (args.no_match or cfg.model == "transformer")
                  else match_ffn(cfg, target))
    return cfg, target


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _read_wikitext(data_dir):
    if data_dir:
        out = {}
        for split, names in dict(train=["wiki.train.raw", "wiki.train.tokens"],
                                 valid=["wiki.valid.raw", "wiki.valid.tokens"],
                                 test=["wiki.test.raw", "wiki.test.tokens"]).items():
            for n in names:
                p = os.path.join(data_dir, n)
                if os.path.exists(p):
                    out[split] = open(p, encoding="utf-8").read().splitlines(keepends=True)
                    break
            else:
                raise FileNotFoundError(f"No file for split '{split}' in {data_dir}")
        return out
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    return {k: ds[v]["text"] for k, v in dict(train="train", valid="validation", test="test").items()}


def synthetic_data(vocab=512, seed=0):
    """Noisy deterministic bigram stream for smoke tests when WikiText-2 is unavailable."""
    g = torch.Generator().manual_seed(seed)
    table = torch.randperm(vocab, generator=g)

    def make(n):
        x = torch.empty(n, dtype=torch.long)
        x[0] = 0
        noise = torch.rand(n, generator=g) < 0.2
        rnd = torch.randint(0, vocab, (n,), generator=g)
        for i in range(1, n):
            x[i] = rnd[i] if noise[i] else table[x[i - 1]]
        return x
    return dict(train=make(200_000), valid=make(20_000), test=make(20_000), vocab=vocab)


def load_data(args):
    if args.data == "synthetic":
        return synthetic_data()
    os.makedirs(args.cache_dir, exist_ok=True)
    cache = os.path.join(args.cache_dir, f"wikitext2_bpe{args.vocab_size}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    from tokenizers import ByteLevelBPETokenizer
    texts = _read_wikitext(args.data_dir)
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(texts["train"], vocab_size=args.vocab_size, min_frequency=2)
    enc = lambda lines: torch.tensor([i for e in tok.encode_batch(lines) for i in e.ids], dtype=torch.long)
    d = dict(train=enc(texts["train"]), valid=enc(texts["valid"]), test=enc(texts["test"]),
             vocab=tok.get_vocab_size())
    torch.save(d, cache)
    return d


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, data, T, bs, device):
    """Mean token NLL over non-overlapping windows of length T (each window starts with no context)."""
    model.eval()
    n = (data.numel() - 1) // T
    x = data[: n * T].view(n, T)
    y = data[1: n * T + 1].view(n, T)
    tot = 0.0
    for i in range(0, n, bs):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x[i:i + bs])
        tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y[i:i + bs].reshape(-1),
                               reduction="sum").item()
    return tot / (n * T)


def lr_at(step, total, lr, warmup_frac=0.05, min_frac=0.1):
    w = max(1, int(total * warmup_frac))
    if step < w:
        return lr * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p)))


def run_name(args):
    var = ""
    if args.model == "secondorder":
        var = f"-{args.so_mode}"
    if args.model == "complex":
        var = f"-{args.omega_init}"
    return f"{args.model}{var}_{args.size}_T{args.seq_len}_s{args.seed}"


def train(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    data = load_data(args)
    args.vocab_actual = data["vocab"]
    cfg, target = build_cfg(args)
    model = LM(cfg).to(device)
    npar = sum(p.numel() for p in model.parameters())
    name = args.name or run_name(args)
    print(f"[{name}] params={npar:,} (reference {target:,}, diff {100 * (npar / target - 1):+.2f}%) cfg={cfg}", flush=True)

    T = cfg.seq_len
    B = max(1, args.tokens_per_batch // T)
    tok_per_step = B * T
    total_steps = max(1, args.max_tokens // tok_per_step)
    train_ids, val_ids, test_ids = (data[k].to(device) for k in ("train", "valid", "test"))

    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)],
                            lr=args.lr, betas=(0.9, 0.95))
    ar = torch.arange(T, device=device)
    best, best_state, bad, hist = float("inf"), None, 0, []
    train_time, timed_steps, t_all = 0.0, 0, time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(total_steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, args.lr)
        starts = torch.randint(0, train_ids.numel() - T - 1, (B,), device=device)
        idx = starts[:, None] + ar[None, :]
        x, y = train_ids[idx], train_ids[idx + 1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step >= 5:
            train_time += time.time() - t0
            timed_steps += 1
        if not math.isfinite(loss.item()):
            raise RuntimeError("Loss diverged (non-finite).")

        if (step + 1) % args.eval_every == 0 or step + 1 == total_steps:
            val_nll = evaluate(model, val_ids, T, B, device)
            hist.append(dict(step=step + 1, tokens=(step + 1) * tok_per_step, train_loss=loss.item(),
                             val_ppl=math.exp(val_nll)))
            print(f"[{name}] step {step + 1}/{total_steps} loss {loss.item():.3f} val_ppl {math.exp(val_nll):.2f}", flush=True)
            if val_nll < best - 1e-4:
                best, bad = val_nll, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"[{name}] early stop", flush=True)
                    break

    model.load_state_dict(best_state)
    model.set_tracking(True)
    test_nll = evaluate(model, test_ids, T, B, device)
    r = model.firing_rate()
    model.set_tracking(False)
    val_nll = evaluate(model, val_ids, T, B, device)
    en = model.energy_per_token(T)
    res = dict(name=name, model=args.model, size=args.size, seq_len=T, seed=args.seed,
               variant=args.so_mode if args.model == "secondorder" else (args.omega_init if args.model == "complex" else ""),
               params=npar, ref_params=target, cfg=asdict(cfg),
               val_ppl=math.exp(val_nll), test_ppl=math.exp(test_nll),
               firing_rate=r, sparsity=(1 - r) if r == r else None,
               energy_nJ_per_token=en["energy_nJ"], mac_per_token=en["mac"], ac_per_token=en["ac"],
               step_ms=1000 * train_time / max(1, timed_steps), tokens_per_step=tok_per_step,
               peak_mem_MB=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
               steps_run=hist[-1]["step"], wall_s=time.time() - t_all, history=hist)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[{name}] DONE val_ppl {res['val_ppl']:.2f} test_ppl {res['test_ppl']:.2f} "
          f"sparsity {res['sparsity']} E {res['energy_nJ_per_token']:.1f} nJ/token step {res['step_ms']:.1f} ms", flush=True)
    return res


# --------------------------------------------------------------------------- #
# Self-test: correctness of the parallel kernels and the whole pipeline
# --------------------------------------------------------------------------- #
def selftest(args):
    torch.manual_seed(0)
    ok = True

    def check(label, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {label} {extra}")

    print("1. Parallel convolution versus sequential recurrence (float64)")
    C, T = 8, 256
    I = torch.randn(2, T, C, dtype=torch.float64)
    for kind in ("stateleaky", "complex", "secondorder"):
        cfg = Cfg(model=kind, width=C, seq_len=T, so_mode="dual", vocab=32, layers=1, heads=2, ffn=16)
        m = SpikingMixer(cfg).double()
        u_c, v_c = m.states(I)
        beta = torch.sigmoid(m.bh.detach())
        v = torch.zeros(2, C, dtype=torch.float64)
        vs, us = [], []
        if kind == "complex":
            lam = beta.to(torch.complex128) * torch.exp(1j * m.omega.detach().to(torch.complex128))
            z = torch.zeros(2, C, dtype=torch.complex128)
            for t in range(T):
                z = lam * z + I[:, t]
                vs.append(z.real)
        elif kind == "stateleaky":
            for t in range(T):
                v = beta * v + I[:, t]
                vs.append(v)
        else:
            alpha, u = torch.sigmoid(m.ah.detach()), torch.zeros(2, C, dtype=torch.float64)
            for t in range(T):
                u = alpha * u + I[:, t]
                v = beta * v + u
                us.append(u)
                vs.append(v)
        err = (torch.stack(vs, 1) - v_c).abs().max().item()
        scale = v_c.abs().max().item()
        check(f"{kind} v_t", err < 1e-3 * scale, f"(max err {err:.2e}, scale {scale:.1f})")
        if kind == "secondorder":
            err_u = (torch.stack(us, 1) - u_c).abs().max().item()
            check("secondorder u_t", err_u < 1e-3 * u_c.abs().max().item(), f"(max err {err_u:.2e})")

    print("2. Second-order kernel equals the convolution of two first-order kernels")
    la, lb = F.logsigmoid(torch.randn(6)), F.logsigmoid(torch.randn(6))
    la[0] = lb[0]  # exercise the alpha == beta limit
    h2 = second_order_kernel(la, lb, 64)
    ha, hb = real_kernel(la, 64), real_kernel(lb, 64)
    ref = torch.stack([torch.stack([(ha[c, : k + 1] * hb[c, : k + 1].flip(0)).sum() for k in range(64)])
                       for c in range(6)])
    check("h_alpha * h_beta", (h2 - ref).abs().max() < 1e-4, f"(max err {(h2 - ref).abs().max():.2e})")

    print("3. Parameter matching, causality, gradients (small config)")
    a = argparse.Namespace(**{**vars(args), "size": "tiny", "seq_len": 64, "vocab_actual": 128, "no_match": False,
                              "layers": None, "width": None, "heads": None})
    counts = {}
    for model in ("transformer", "gru", "stateleaky", "complex", "secondorder"):
        a.model = model
        cfg, target = build_cfg(a)
        net = LM(cfg)
        counts[model] = n_params(cfg)
        diff = 100 * (counts[model] / target - 1)
        check(f"{model}: params {counts[model]:,} vs ref {target:,}", abs(diff) < 1.5, f"({diff:+.2f}%)")
        net.eval()
        idx = torch.randint(0, 128, (2, 64))
        idx2 = idx.clone()
        idx2[:, 32:] = torch.randint(0, 128, (2, 32))
        d = (net(idx)[:, :32] - net(idx2)[:, :32]).abs().max().item()
        check(f"{model}: causal", d < 1e-4, f"(leak {d:.1e})")
        net.train()
        loss = F.cross_entropy(net(idx).reshape(-1, 128), idx.reshape(-1))
        loss.backward()
        gn = sum(p.grad.norm() ** 2 for p in net.parameters() if p.grad is not None) ** 0.5
        check(f"{model}: finite gradient", torch.isfinite(gn) and gn > 0, f"(norm {gn:.3f})")
    for mode in ("single", "cascade"):
        a.model, a.so_mode = "secondorder", mode
        cfg, _ = build_cfg(a)
        net = LM(cfg)
        loss = F.cross_entropy(net(idx).reshape(-1, 128), idx.reshape(-1))
        loss.backward()
        check(f"secondorder-{mode}: forward/backward", torch.isfinite(loss).item())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = torch.arange(80)
        plt.figure(figsize=(6, 3.2))
        plt.plot(k, 0.9 ** k.float(), label=r"StateLeaky $\beta^k$")
        plt.plot(k, (k + 1).float() * 0.9 ** k.float() / 10, label=r"2nd order $(k+1)\beta^k$ (scaled)")
        plt.plot(k, 0.95 ** k.float() * torch.cos(0.3 * k.float()), label=r"Complex $\beta^k\cos(\omega k)$")
        plt.axhline(0, color="gray", lw=0.5)
        plt.xlabel("timestep k"), plt.ylabel(r"$h_k$"), plt.legend(fontsize=7), plt.tight_layout()
        os.makedirs(args.out, exist_ok=True)
        plt.savefig(os.path.join(args.out, "kernel_demo.png"), dpi=200)
        print("  saved kernel_demo.png")
    except ImportError:
        pass
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="stateleaky",
                   choices=["transformer", "gru", "stateleaky", "complex", "secondorder"])
    p.add_argument("--size", default="small", choices=["tiny", "small", "medium"])
    p.add_argument("--layers", type=int), p.add_argument("--width", type=int), p.add_argument("--heads", type=int)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--so_mode", default="dual", choices=["dual", "single", "cascade"])
    p.add_argument("--omega_init", default="log", choices=["log", "uniform", "zero"])
    p.add_argument("--theta", type=float, default=1.0)
    p.add_argument("--sg_k", type=float, default=25.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no_match", action="store_true", help="skip parameter matching (ffn = 4C)")
    p.add_argument("--data", default="wikitext", choices=["wikitext", "synthetic"])
    p.add_argument("--data_dir", default=None, help="folder with wiki.{train,valid,test}.raw (offline)")
    p.add_argument("--cache_dir", default="data_cache")
    p.add_argument("--vocab_size", type=int, default=8192)
    p.add_argument("--max_tokens", type=int, default=40_000_000, help="identical token budget for every run")
    p.add_argument("--tokens_per_batch", type=int, default=32768)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--name", default=None)
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = get_args()
    if args.selftest:
        raise SystemExit(0 if selftest(args) else 1)
    train(args)
