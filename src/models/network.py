"""Stage F: lightweight causal model (Sec. 5.6, Eqs. 11-15)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def robust_normalize(x, mask, eps=1e-6, clip=8.0):
    """Eq. (3): per-window, per-lead (x - median) / (1.4826 MAD + eps), clipped to [-clip, clip].
    Uses only the samples of the current window; invalid samples are zeroed afterwards."""
    med = x.median(dim=-1, keepdim=True).values
    mad = (x - med).abs().median(dim=-1, keepdim=True).values
    z = ((x - med) / (1.4826 * mad + eps)).clamp(-clip, clip)
    return z * mask


class ResBlock(nn.Module):
    def __init__(self, cin, cout, k, stride, groups, act, dropout):
        super().__init__()
        g = lambda c: nn.GroupNorm(min(groups, c), c)
        self.conv1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.n1 = g(cout)
        self.conv2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.n2 = g(cout)
        self.skip = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv1d(cin, cout, 1, stride=stride, bias=False), g(cout))
        self.act = nn.GELU() if act == "gelu" else nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(self.act(self.n1(self.conv1(x))))
        h = self.n2(self.conv2(h))
        return self.act(h + self.skip(x))


class Encoder(nn.Module):
    """Eq. (11): e_t = f_theta(X~_t, m_t). Input channels = normalized leads + their validity masks."""

    def __init__(self, n_leads, mc):
        super().__init__()
        blocks, cin = [], 2 * n_leads
        for w, k, s in zip(mc["encoder_widths"], mc["encoder_kernels"], mc["encoder_strides"]):
            blocks.append(ResBlock(cin, w, k, s, mc["groupnorm_groups"], mc["activation"], mc["dropout"]))
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = cin

    def forward(self, x, mask):
        return self.blocks(torch.cat([x, mask], dim=1)).mean(dim=-1)   # global average pooling


class BeatAF(nn.Module):
    """Encoder (+ optional RR embedding) -> unidirectional GRU (Eq. 12) -> state/onset/offset heads (Eqs. 13-15).

    model.temporal: "gru" (primary) or "none" (independent CNN baseline).
    model.bidirectional: non-causal upper-bound ablation only.
    model.use_ecg / rr.enabled select morphology-only, RR-only or fused representations."""

    def __init__(self, cfg, rr_dim):
        super().__init__()
        mc = cfg["model"]
        self.cfg = cfg
        self.leads = mc["leads"]
        self.use_ecg, self.use_rr = mc["use_ecg"], cfg["rr"]["enabled"]
        d = 0
        if self.use_ecg:
            self.encoder = Encoder(len(self.leads), mc)
            d += self.encoder.out_dim
        if self.use_rr:
            self.rr_mlp = nn.Sequential(nn.Linear(rr_dim, mc["rr_embed"]), nn.GELU(), nn.Linear(mc["rr_embed"], mc["rr_embed"]))
            d += mc["rr_embed"]
        self.temporal = mc["temporal"]
        self.bidirectional = mc["bidirectional"]
        if self.temporal == "gru":
            self.gru = nn.GRU(d, mc["gru_hidden"], batch_first=True, bidirectional=self.bidirectional)
            h = mc["gru_hidden"] * (2 if self.bidirectional else 1)
        else:
            h = d
        self.head_state = nn.Linear(h, 1)
        self.transition_heads = mc["transition_heads"]
        if self.transition_heads:
            self.head_on, self.head_off = nn.Linear(h, 1), nn.Linear(h, 1)
        self.sc = cfg["signal"]

    def embed(self, x, mask, rr):
        """Per-window embeddings e'_t = [e_t; g_phi(u_t)] for x [n, 2, L], mask [n, 2, L], rr [n, F]."""
        parts = []
        if self.use_ecg:
            x, mask = x[:, self.leads], mask[:, self.leads]
            xn = robust_normalize(x, mask, self.sc["norm_eps"], self.sc["norm_clip"])
            parts.append(self.encoder(xn, mask))
        if self.use_rr:
            parts.append(self.rr_mlp(rr))
        return torch.cat(parts, dim=-1)

    def heads(self, h):
        z = self.head_state(h).squeeze(-1)
        if self.transition_heads:
            return z, self.head_on(h).squeeze(-1), self.head_off(h).squeeze(-1)
        return z, None, None

    def temporal_forward(self, e):
        """e [B, T, d] -> logits per step; step t only sees steps <= t unless bidirectional."""
        h = self.gru(e)[0] if self.temporal == "gru" else e
        return self.heads(h)

    def forward(self, x, mask, rr):
        """x, mask [B, K, 2, L]; rr [B, K, F] -> (state, onset, offset) logits [B, K]."""
        B, K = x.shape[:2]
        e = self.embed(x.flatten(0, 1), mask.flatten(0, 1), rr.flatten(0, 1)).view(B, K, -1)
        return self.temporal_forward(e)
