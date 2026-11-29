"""R2 models: N-BEATS(x), PatchTST, TiDE and TFT, written in plain PyTorch from the papers (the
neuralforecast package is not in the Alliance wheelhouse), with one training loop shared by all four.

Protocol (r2_plan.md 2 and 4.3; the same information and rules as the experiment's LSTM,
exp1/src/baselines.py LSTMBaseline with lstm_input ffill_mask):
  - one window per patient: input hours 0-23, target hours 24-47 (fixed origin);
  - each variable standardized with the training patients' observation-window mean and SD;
  - input values: last measured value carried forward; before the first measurement (or never
    measured) 0, the training mean; plus a 0/1 "measured this hour" channel;
  - target: the standardized horizon values ("level") or, with target "change", the head's output is
    added to the variable's last measured value (0 if never measured), exactly as LSTM target delta;
  - masked loss (MAE or MSE) over observed horizon cells only;
  - a separate global model per variable, trained across the training patients; with exog on
    (N-BEATSx, TiDE, TFT) the other variables' carried-forward values and masks are past covariates;
  - fixed number of steps, Adam, fixed batch size, no early stopping, seeded initialization and batches;
  - point forecast back in clinical units, clipped to the valid range as GBM/LSTM forecasts are
    (exp1/src/pipeline.py _clip_to_valid); the number of clipped values is recorded;
  - model-stated half-width = 1.645 x per-variable SD of the training residuals (clinical units).
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn

T_IN, T_OUT = 24, 24


# ---------------------------------------------------------------- adapter
class Adapter:
    """Standardization, carry-forward inputs, masks, anchors and targets for arrays (n, 24, V)."""

    def __init__(self, norm_mean: np.ndarray, norm_std: np.ndarray):
        self.mean = np.asarray(norm_mean, float)
        self.std = np.asarray(norm_std, float)

    def standardize(self, x):
        return (x - self.mean) / self.std

    def destandardize(self, z):
        return z * self.std + self.mean

    def inputs(self, X):
        """(values (n,24,V) carried forward, 0 before the first measurement; mask (n,24,V) 0/1;
        anchor (n,V) last measured standardized value, 0 if never measured)."""
        z = self.standardize(X)
        measured = ~np.isnan(z)
        hours = np.arange(z.shape[1])[None, :, None]
        last = np.maximum.accumulate(np.where(measured, hours, 0), axis=1)
        filled = np.nan_to_num(np.take_along_axis(z, last, axis=1), nan=0.0)
        anchor = np.nan_to_num(np.take_along_axis(z, last[:, -1:, :], axis=1)[:, 0, :], nan=0.0)
        return filled, measured.astype(float), anchor

    def targets(self, Y):
        """Standardized horizon (NaN where unobserved)."""
        return self.standardize(Y)


# ---------------------------------------------------------------- architectures
class NBEATS(nn.Module):
    """N-BEATS (Oreshkin et al., 2020) / N-BEATSx (Olivares et al., 2022). Blocks of fully connected
    layers; each block reads [residual history, mask, exogenous history], removes its backcast from
    the residual history and adds its forecast. Generic: 3 identity-basis blocks. Interpretable: a
    trend block (polynomial basis, degree 2) and a seasonality block (Fourier basis, 2 harmonics),
    as in neuralforecast's NBEATS. 2 hidden layers per block."""

    def __init__(self, n_exog: int, hidden: int = 256, stacks: str = "generic", n_layers: int = 2, **_):
        super().__init__()
        self.kinds = ["identity"] * 3 if stacks == "generic" else ["trend", "seasonality"]
        in_dim = T_IN * (2 + n_exog)
        self.blocks = nn.ModuleList()
        self.bases = []
        for kind in self.kinds:
            if kind == "identity":
                bb, bf = torch.eye(T_IN), torch.eye(T_OUT)
            elif kind == "trend":
                bb, bf = self._poly(T_IN, 3), self._poly(T_OUT, 3)
            else:
                bb, bf = self._fourier(T_IN, 2), self._fourier(T_OUT, 2)
            layers, d = [], in_dim
            for _ in range(n_layers):
                layers += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            self.blocks.append(nn.ModuleDict({"mlp": nn.Sequential(*layers),
                                              "theta_b": nn.Linear(hidden, bb.shape[0], bias=False),
                                              "theta_f": nn.Linear(hidden, bf.shape[0], bias=False)}))
            self.bases.append((bb, bf))
        for i, (bb, bf) in enumerate(self.bases):
            self.register_buffer(f"bb{i}", bb)
            self.register_buffer(f"bf{i}", bf)

    @staticmethod
    def _poly(t, n):
        x = torch.arange(t, dtype=torch.float32) / t
        return torch.stack([x ** p for p in range(n)])

    @staticmethod
    def _fourier(t, harmonics):
        # neuralforecast SeasonalityBasis frequencies
        freqs = np.append(np.zeros(1), np.arange(harmonics, harmonics / 2 * T_OUT) / harmonics)
        grid = np.arange(t)[:, None] / T_OUT * freqs[None, :]
        b = np.concatenate([np.cos(2 * np.pi * grid).T, np.sin(2 * np.pi * grid).T], 0)
        return torch.tensor(b, dtype=torch.float32)

    def forward(self, y, m, ex):
        resid = y
        out = 0
        for i, blk in enumerate(self.blocks):
            parts = [resid, m] + ([ex.flatten(1)] if ex is not None else [])
            h = blk["mlp"](torch.cat(parts, 1))
            resid = resid - blk["theta_b"](h) @ getattr(self, f"bb{i}")
            out = out + blk["theta_f"](h) @ getattr(self, f"bf{i}")
        return out


class PatchTST(nn.Module):
    """PatchTST (Nie et al., 2023), channel-independent: RevIN on the input series, patches of length
    patch_len with stride patch_len/2 (the end padded by repeating the last value), linear patch
    embedding + learned positions, Transformer encoder (3 layers, 4 heads, d_ff = 2 x hidden,
    dropout 0.2), flatten head to 24 steps, RevIN de-normalization. Values only: PatchTST takes no
    covariates, so the mask is not an input (as in the library, where it only masks the loss)."""

    def __init__(self, n_exog: int, patch_len: int = 4, hidden: int = 64, heads: int = 4, layers: int = 3,
                 dropout: float = 0.2, change: bool = False, **_):
        super().__init__()
        self.p, self.s, self.change = patch_len, patch_len // 2, change
        n_patches = (T_IN - self.p) // self.s + 2
        self.embed = nn.Linear(self.p, hidden)
        self.pos = nn.Parameter(torch.empty(n_patches, hidden).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(n_patches * hidden, T_OUT)

    def forward(self, y, m, ex):
        mu = y.mean(1, keepdim=True)
        sd = torch.sqrt(y.var(1, keepdim=True, unbiased=False) + 1e-5)
        z = (y - mu) / sd
        z = torch.cat([z, z[:, -1:].expand(-1, self.s)], 1)
        patches = z.unfold(1, self.p, self.s)                 # (B, n_patches, p)
        h = self.encoder(self.drop(self.embed(patches) + self.pos))
        out = self.head(h.flatten(1))
        return out * sd if self.change else out * sd + mu     # change: scale only (added to the anchor)


class _Res(nn.Module):
    """TiDE residual block: dense-ReLU-dense, dropout, linear skip, layer norm."""

    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out), nn.Dropout(dropout))
        self.skip = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        return self.norm(self.f(x) + self.skip(x))


class TiDE(nn.Module):
    """TiDE (Das et al., 2023): past covariates (mask, and with exog the other variables) projected per
    hour to temporal_width 4; dense encoder and decoder (one residual block each, hidden size `hidden`)
    over [history, projected covariates]; decoder output (24 x decoder_dim) passed per hour through a
    temporal decoder residual block (hidden 128); plus a linear skip from history to horizon.
    Dropout 0.3 and layer norm, as neuralforecast's defaults. No future covariates."""

    def __init__(self, n_exog: int, hidden: int = 128, decoder_dim: int = 8, width: int = 4,
                 temporal_hidden: int = 128, dropout: float = 0.3, **_):
        super().__init__()
        self.decoder_dim = decoder_dim
        self.proj = _Res(1 + n_exog, hidden, width, dropout)
        self.encoder = _Res(T_IN + T_IN * width, hidden, hidden, dropout)
        self.decoder = _Res(hidden, hidden, T_OUT * decoder_dim, dropout)
        self.temporal = _Res(decoder_dim, temporal_hidden, 1, dropout)
        self.skip = nn.Linear(T_IN, T_OUT)

    def forward(self, y, m, ex):
        cov = m[..., None] if ex is None else torch.cat([m[..., None], ex], 2)
        e = self.encoder(torch.cat([y, self.proj(cov).flatten(1)], 1))
        d = self.decoder(e).view(-1, T_OUT, self.decoder_dim)
        return self.temporal(d)[..., 0] + self.skip(y)


class _GRN(nn.Module):
    """TFT gated residual network (no static context)."""

    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(d_hidden, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.drop(self.fc2(nn.functional.elu(self.fc1(x))))
        return self.norm(self.skip(x) + nn.functional.glu(self.gate(h), -1))


class _GateNorm(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.drop, self.gate, self.norm = nn.Dropout(dropout), nn.Linear(d, 2 * d), nn.LayerNorm(d)

    def forward(self, x, skip):
        return self.norm(skip + nn.functional.glu(self.gate(self.drop(x)), -1))


class TFT(nn.Module):
    """Temporal Fusion Transformer (Lim et al., 2021), point forecast, no static covariates and no
    future-known inputs. Past inputs per hour (value, mask, and with exog the other variables' values
    and masks) are embedded per input and combined by a variable selection network; an LSTM encoder
    reads the 24 past hours and an LSTM decoder runs over the 24 future hours with learned per-hour
    embeddings as input (the hour index is the only thing known about the future); gated skip and
    layer norm; a GRN in place of static enrichment; interpretable multi-head attention (shared value
    projection, causal mask) over the 48 hours; position-wise GRN; dense output per future hour."""

    def __init__(self, n_exog: int, hidden: int = 64, heads: int = 4, dropout: float = 0.1, **_):
        super().__init__()
        d, self.heads, self.n_in = hidden, heads, 2 + n_exog
        self.emb = nn.ModuleList([nn.Linear(1, d) for _ in range(self.n_in)])
        self.vsn_w = _GRN(self.n_in * d, d, self.n_in, dropout)
        self.vsn_v = nn.ModuleList([_GRN(d, d, d, dropout) for _ in range(self.n_in)])
        self.fut = nn.Parameter(torch.randn(T_OUT, d) * 0.02)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.post_lstm = _GateNorm(d, dropout)
        self.enrich = _GRN(d, d, d, dropout)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v = nn.Linear(d, d // heads)
        self.o = nn.Linear(d // heads, d)
        self.attn_drop = nn.Dropout(dropout)
        self.post_attn = _GateNorm(d, dropout)
        self.ff = _GRN(d, d, d, dropout)
        self.post_ff = _GateNorm(d, dropout)
        self.out = nn.Linear(d, 1)
        mask = torch.triu(torch.ones(T_IN + T_OUT, T_IN + T_OUT, dtype=torch.bool), 1)
        self.register_buffer("causal", mask)

    def forward(self, y, m, ex):
        inp = [y[..., None], m[..., None]] + ([ex[..., j:j + 1] for j in range(ex.shape[2])] if ex is not None else [])
        e = [f(x) for f, x in zip(self.emb, inp)]                              # n_in x (B, 24, d)
        w = torch.softmax(self.vsn_w(torch.cat(e, -1)), -1)                     # (B, 24, n_in)
        past = sum(w[..., j:j + 1] * g(e[j]) for j, g in enumerate(self.vsn_v))  # (B, 24, d)
        fut = self.fut[None].expand(y.shape[0], -1, -1)
        he, state = self.enc(past)
        hd, _ = self.dec(fut, state)
        x_in = torch.cat([past, fut], 1)
        h = self.post_lstm(torch.cat([he, hd], 1), x_in)
        enr = self.enrich(h)
        B, T, d = enr.shape
        dh = d // self.heads
        q = self.q(enr).view(B, T, self.heads, dh).transpose(1, 2)
        k = self.k(enr).view(B, T, self.heads, dh).transpose(1, 2)
        v = self.v(enr)[:, None]                                               # shared across heads
        a = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        a = self.attn_drop(torch.softmax(a.masked_fill(self.causal, float("-inf")), -1))
        att = self.o((a @ v).mean(1))
        z = self.post_attn(att, enr)
        z = self.post_ff(self.ff(z), h)
        return self.out(z[:, T_IN:])[..., 0]


ARCH = {"nbeats": NBEATS, "patchtst": PatchTST, "tide": TiDE, "tft": TFT}


def config_hash(model: str, params: dict, seed: int, extra: str = "") -> str:
    s = json.dumps({"model": model, "params": params, "seed": seed, "extra": extra}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- fit / predict for all variables
class R2Forecaster:
    """One model per variable. fit() on training arrays; predict() returns forecasts in clinical units
    clipped to the valid range and the model-stated half-widths."""

    def __init__(self, model: str, params: dict, adapter: Adapter, valid_range: np.ndarray, seed: int,
                 batch_size: int = 128, exog_allowed: bool = True):
        self.model, self.params, self.ad, self.seed = model, dict(params), adapter, seed
        self.valid = np.asarray(valid_range, float)
        self.batch_size = batch_size
        self.exog = bool(params.get("exog", False)) and model != "patchtst" and exog_allowed
        self.change = params.get("target", "level") == "change"
        self.nets = []
        self.residual_sd = None
        self.timing = {}
        self.final_loss = []

    def _tensors(self, X):
        vals, mask, anchor = self.ad.inputs(X)
        return (torch.tensor(vals, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32),
                torch.tensor(anchor, dtype=torch.float32))

    def _exog(self, vals, mask, v):
        if not self.exog:
            return None
        others = [j for j in range(vals.shape[2]) if j != v]
        return torch.cat([vals[:, :, others], mask[:, :, others]], 2)

    def _net(self, n_exog):
        kw = {k: v for k, v in self.params.items() if k not in ("target", "loss", "max_steps", "lr", "exog")}
        if self.model == "patchtst":
            kw["change"] = self.change
        return ARCH[self.model](n_exog, **kw)

    def _forward(self, net, vals, mask, anchor, v, idx=None):
        sl = slice(None) if idx is None else idx
        y, m = vals[sl, :, v], mask[sl, :, v]
        ex = self._exog(vals[sl], mask[sl], v)
        out = net(y, m, ex)
        return out + anchor[sl, v:v + 1] if self.change else out

    def fit(self, X, Y):
        t0 = time.time()
        vals, mask, anchor = self._tensors(X)
        tgt = self.ad.targets(Y)
        T = torch.tensor(np.nan_to_num(tgt, nan=0.0), dtype=torch.float32)
        M = torch.tensor(~np.isnan(tgt), dtype=torch.float32)
        V = X.shape[2]
        n_exog = 2 * (V - 1) if self.exog else 0
        loss_fn = (lambda e: e.abs()) if self.params.get("loss", "mae") == "mae" else (lambda e: e ** 2)
        n = X.shape[0]
        self.nets = []
        for v in range(V):
            torch.manual_seed(self.seed)
            net = self._net(n_exog)
            opt = torch.optim.Adam(net.parameters(), lr=float(self.params["lr"]))
            gen = torch.Generator().manual_seed(self.seed)
            net.train()
            for step in range(int(self.params["max_steps"])):
                idx = torch.randint(0, n, (self.batch_size,), generator=gen)
                pred = self._forward(net, vals, mask, anchor, v, idx)
                mm = M[idx, :, v]
                loss = (loss_fn(pred - T[idx, :, v]) * mm).sum() / mm.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.final_loss.append(float(loss.item()))
            net.eval()
            self.nets.append(net)
        self.timing["fit_s"] = time.time() - t0
        pred = self._predict_raw(X)
        resid = Y - pred
        sd = np.nanstd(resid, axis=(0, 1))
        sd[np.isnan(sd) | (sd == 0)] = 1.0
        self.residual_sd = sd
        return self

    @torch.no_grad()
    def _predict_raw(self, X):
        vals, mask, anchor = self._tensors(X)
        out = np.stack([self._forward(net, vals, mask, anchor, v).numpy() for v, net in enumerate(self.nets)], 2)
        return self.ad.destandardize(out.astype(float))

    def predict(self, X):
        t0 = time.time()
        raw = self._predict_raw(X)
        clipped = np.clip(raw, self.valid[:, 0], self.valid[:, 1])
        self.timing.setdefault("predict_s", []).append(time.time() - t0)
        hw = np.broadcast_to(1.645 * self.residual_sd, raw.shape).copy()
        return {"y_pred": clipped, "half_width": hw, "clipped_count": int((clipped != raw).sum()),
                "n_nonfinite": int((~np.isfinite(raw)).sum())}


# ---------------------------------------------------------------- metrics
def per_patient_smape(y, f):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = 2 * np.abs(y - f) / (np.abs(y) + np.abs(f) + 1e-8)
    s[np.isnan(y) | np.isnan(f)] = np.nan
    flat = s.reshape(len(s), -1)
    n = (~np.isnan(flat)).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(flat, 1) / np.maximum(n, 1), np.nan)


def conformal_factor(y_true, y_pred, halfwidth, alpha):
    """exp1/src/calibrate.py conformal_factor."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(halfwidth)) & (halfwidth > 0)
    scores = np.sort(np.abs(y_true[mask] - y_pred[mask]) / halfwidth[mask])
    n = len(scores)
    if n == 0:
        return None
    rank = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(scores[rank - 1])
