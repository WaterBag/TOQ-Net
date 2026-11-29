"""One-based query hours, zero-based SOFA indices and target-end censoring."""
HORIZONS = (4, 8, 16, 24)


def endpoints(horizon):
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported forecast horizon {horizon}")
    return [(i, i + horizon) for i in range(72 - horizon)]


def increased(current_score, future_score):
    return future_score > current_score


def has_followup(future_index, followup_hours):
    return future_index + 1 <= followup_hours


def point_targets(sofa, followup, horizon):
    import numpy as np
    pairs = endpoints(horizon)
    scores = np.asarray(sofa)
    end = np.asarray(followup)
    if scores.shape != (len(end), 72, 6) or end.ndim != 1 or not np.isfinite(end).all():
        raise ValueError("Expected aligned 72-hour × 6-organ SOFA and follow-up hours")
    if not np.isin(scores, range(5)).all():
        raise ValueError("Expected imputed integer SOFA scores in [0, 4]")
    current, future = zip(*pairs)
    targets = increased(scores[:, current], scores[:, future]).astype(np.float32)
    valid = has_followup(np.asarray(future)[None, :], end[:, None])
    return targets, valid
