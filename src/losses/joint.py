"""Stage G: joint state, boundary, burden and topology loss (Sec. 5.7, Eqs. 16-23)."""
import torch
import torch.nn.functional as F


def state_loss(z, r, w=None):
    """Eq. (16): weighted soft-target BCE; ignored windows carry zero weight."""
    w = torch.ones_like(r) if w is None else w
    return (w * F.binary_cross_entropy_with_logits(z, r, reduction="none")).sum() / w.sum().clamp_min(1.0)


def focal_bce(z, q, gamma):
    """Focal BCE with soft targets: -[q (1-p)^g log p + (1-q) p^g log(1-p)]."""
    p = torch.sigmoid(z)
    return -(q * (1 - p) ** gamma * F.logsigmoid(z) + (1 - q) * p ** gamma * F.logsigmoid(-z))


def transition_loss(z_on, z_off, q_on, q_off, gamma=2.0):
    """Eq. (17)."""
    return 0.5 * (focal_bce(z_on, q_on, gamma).mean() + focal_bce(z_off, q_off, gamma).mean())


def total_variation(u):
    """Eq. (20): TV(u) = sum_t |u_t - u_{t-1}| along the last dimension."""
    return (u[..., 1:] - u[..., :-1]).abs().sum(-1)


def burden_loss(p, r, delta):
    """Eqs. (18)-(19): Huber between chunk-mean predicted and reference burden."""
    return F.huber_loss(p.mean(-1), r.mean(-1), delta=delta)


def topology_loss(p, r, delta):
    """Eq. (21): Huber((TV(p_C) - TV(r_C)) / (TV(r_C) + 1))."""
    tv_r = total_variation(r)
    rel = (total_variation(p) - tv_r) / (tv_r + 1.0)
    return F.huber_loss(rel, torch.zeros_like(rel), delta=delta)


def smooth_loss(p, stable, eps=1e-6):
    """Eq. (22): mean |p_t - p_{t-S}| over consecutive stable decisions with no reference boundary."""
    d = (p[..., 1:] - p[..., :-1]).abs()
    m = stable[..., 1:]
    return (m * d).sum() / (m.sum() + eps)


def joint_loss(out, batch, lc):
    """Eq. (23). Returns total and per-component values (components with lambda 0 are skipped)."""
    z, z_on, z_off = out
    r = batch["r"]
    p = torch.sigmoid(z)
    parts = {"state": state_loss(z, r, batch.get("w"))}
    if lc["lambda_tr"] > 0 and z_on is not None:
        parts["transition"] = transition_loss(z_on, z_off, batch["q_on"], batch["q_off"], lc["focal_gamma"])
    if lc["lambda_B"] > 0:
        parts["burden"] = burden_loss(p, r, lc["huber_delta_B"])
    if lc["lambda_T"] > 0:
        parts["topology"] = topology_loss(p, r, lc["huber_delta_T"])
    if lc["lambda_S"] > 0:
        parts["smooth"] = smooth_loss(p, batch["stable"])
    lam = {"state": 1.0, "transition": lc["lambda_tr"], "burden": lc["lambda_B"], "topology": lc["lambda_T"],
           "smooth": lc["lambda_S"]}
    total = sum(lam[k] * v for k, v in parts.items())
    return total, parts, lam
