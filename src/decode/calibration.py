"""Stage H: temperature scaling on validation records only (Sec. 5.8, Eq. 24)."""
import numpy as np
from scipy.optimize import minimize_scalar


def _bce(z, r):
    return np.mean(np.logaddexp(0, z) - r * z)


def fit_temperature(logits, targets):
    """Fit T_cal > 0 minimizing soft-target BCE of sigmoid(z / T)."""
    z, r = np.asarray(logits, float), np.asarray(targets, float)
    res = minimize_scalar(lambda lt: _bce(z / np.exp(lt), r), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits, T):
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, float) / T))
