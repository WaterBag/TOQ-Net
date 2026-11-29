import numpy as np
from numba import njit, prange
from sklearn.metrics import roc_auc_score, average_precision_score

@njit(parallel=True, cache=False)
def weighted_metrics(pid, y, ends, weights):
    out = np.empty((weights.shape[0], 2), dtype=np.float64)
    for b in prange(weights.shape[0]):
        tp = 0.0
        fp = 0.0
        ap = 0.0
        auc = 0.0
        start = 0
        for end in ends:
            gp = 0.0
            gn = 0.0
            for k in range(start, end):
                w = weights[b, pid[k]]
                if y[k]:
                    gp += w
                else:
                    gn += w
            auc += gn * (tp + 0.5 * gp)
            tp += gp
            fp += gn
            if tp + fp > 0:
                ap += gp * tp / (tp + fp)
            start = end
        if tp == 0 or fp == 0:
            out[b, 0] = np.nan
            out[b, 1] = np.nan
        else:
            out[b, 0] = auc / (tp * fp)
            out[b, 1] = ap / tp
    return out

def binary(y, p, pid, w, check=False):
    if len(p) == 0:
        return np.full((len(w), 2), np.nan)
    order = np.argsort(-p, kind='stable')
    sp = p[order]
    sy = np.asarray(y[order], dtype=np.uint8)
    si = np.asarray(pid[order], dtype=np.int32)
    ends = np.r_[np.flatnonzero(np.diff(sp) != 0) + 1, len(sp)].astype(np.int64)
    out = weighted_metrics(si, sy, ends, w)
    if check:
        for b in range(min(3, len(w))):
            sw = np.asarray(w[b, pid], dtype=np.float64)
            if (sw * y).sum() == 0 or (sw * (1 - y)).sum() == 0:
                assert np.isnan(out[b]).all()
                continue
            expected = [roc_auc_score(y, p, sample_weight=sw), average_precision_score(y, p, sample_weight=sw)]
            assert np.max(np.abs(out[b] - expected)) < 1e-10, (b, out[b], expected)
    return out

def metrics(d, w, organ_mask=None, check=False, micro=True):
    y = d['target']
    p = d['prob']
    mask = d['mask']
    n, q, _ = y.shape
    pid = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], (n, q))
    out = np.full((len(w), 16), np.nan)
    for o in range(6):
        valid = mask if organ_mask is None else mask & organ_mask[:, :, o]
        out[:, o * 2:o * 2 + 2] = binary(y[:, :, o][valid], p[:, :, o][valid], pid[valid], w, check)
    out[:, 12] = out[:, 0:12:2].mean(axis=1)
    out[:, 13] = out[:, 1:12:2].mean(axis=1)
    if micro:
        valid = np.broadcast_to(mask[:, :, None], y.shape).copy()
        if organ_mask is not None:
            valid &= organ_mask
        pi = np.broadcast_to(pid[:, :, None], y.shape)
        out[:, 14:16] = binary(y[valid], p[valid], pi[valid], w, check)
    return out

def choose_thresholds(y, p):
    order = np.argsort(-p, kind='stable')
    yy = y[order]
    pp = p[order]
    ends = np.r_[np.flatnonzero(np.diff(pp) != 0), len(pp) - 1]
    tp = np.cumsum(yy, dtype=np.float64)[ends]
    fp = ends + 1 - tp
    fn = yy.sum() - tp
    tn = len(yy) - yy.sum() - fp
    f1 = 2 * tp / (2 * tp + fp + fn)
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    out = {}
    for st, minsp in [('specificity_95', 0.95)]:
        best = None
        for i in np.flatnonzero(spec >= minsp):
            if best is None or sens[i] > sens[best] or (np.isclose(sens[i], sens[best], rtol=1e-09, atol=0) and spec[i] > spec[best]):
                best = i
        out[st] = float(pp[ends[best]]) if best is not None else float(np.nextafter(float(p.max()), np.inf))
    return out
