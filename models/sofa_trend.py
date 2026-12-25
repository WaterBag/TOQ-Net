from __future__ import annotations
import numpy as np

ORGAN_NAMES = [
    "respiration",
    "coagulation",
    "liver",
    "cardiovascular",
    "cns",
    "renal",
]


ORGAN_FEATURES = {
    "respiration": ["pao2fio2", "po2", "spo2", "orig_vent"],
    "coagulation": ["platelet"],
    "liver": ["bilirubin_total"],
    "cardiovascular": [
        "map",
        "orig_norepinephrine",
        "orig_epinephrine",
        "orig_dopamine",
        "orig_dobutamine",
    ],
    "cns": ["gcs"],
    "renal": ["creatinine", "orig_urineoutput"],
}


SOFA_TREND_FEATURE_NAMES = [
    "current_sofa",
    "change_4h",
    "change_8h",
    "max_24h",
    "hours_since_last_measurement",
    "query_hour",
    "measured_in_past_4h",
]


def binary_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    valid = np.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="stable")
    sorted_true = y_true[order]
    precision = np.cumsum(sorted_true) / np.arange(1, len(sorted_true) + 1)
    return float((precision * sorted_true).sum() / n_pos)


def organ_observation_mask(
    mask: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, dict[str, list[str]]]:
    name_to_index = {name: idx for idx, name in enumerate(feature_names)}
    observation = np.zeros((*mask.shape[:2], len(ORGAN_NAMES)), dtype=bool)
    used = {}
    for organ_idx, organ in enumerate(ORGAN_NAMES):
        names = [name for name in ORGAN_FEATURES[organ] if name in name_to_index]
        if not names:
            raise ValueError(f"No packet features support measurement recency for {organ}.")
        used[organ] = names
        indices = [name_to_index[name] for name in names]
        observation[:, :, organ_idx] = mask[:, :, indices].astype(bool).any(axis=2)
    return observation, used


def trend_inputs(packet, horizon):
    """Compute predictors from the separate availability-time scoring stream."""
    if "trend_sofa" not in packet:
        raise ValueError("sofa_lr requires trend_sofa. Rebuild the MIMIC packet with data_preparation.prepare.")
    trend = packet["trend_sofa"]
    observed, _ = organ_observation_mask(packet["mask"], list(packet["features"]))
    if trend.shape != observed.shape or trend.shape[1:] != (72, 6) or not np.isin(trend, range(5)).all():
        raise ValueError("Expected trend_sofa with shape (stays, 72, 6) and integer grades in [0, 4].")
    return build_sofa_trend_features(trend, observed, list(range(1, 73 - horizon)))


def build_sofa_trend_features(
    sofa: np.ndarray,
    observation: np.ndarray,
    query_hours: list[int],
) -> np.ndarray:
    n_stays, _, n_organs = sofa.shape
    n_queries = len(query_hours)
    features = np.zeros(
        (n_stays, n_queries, n_organs, len(SOFA_TREND_FEATURE_NAMES)),
        dtype=np.float32,
    )
    last_observed = np.full((n_stays, n_organs), -1, dtype=np.int16)
    recency = np.zeros((n_stays, n_queries, n_organs), dtype=np.float32)
    recent = np.zeros_like(recency)
    for query_idx in range(n_queries):
        current_observed = observation[:, query_idx]
        last_observed[current_observed] = query_idx
        recency[:, query_idx] = np.where(
            last_observed >= 0,
            query_idx - last_observed,
            query_idx + 1,
        )
        start4 = max(0, query_idx - 3)
        recent[:, query_idx] = observation[:, start4 : query_idx + 1].any(axis=1)

        current = sofa[:, query_idx]
        index4 = max(0, query_idx - 4)
        index8 = max(0, query_idx - 8)
        start24 = max(0, query_idx - 23)
        features[:, query_idx, :, 0] = current
        features[:, query_idx, :, 1] = current - sofa[:, index4]
        features[:, query_idx, :, 2] = current - sofa[:, index8]
        features[:, query_idx, :, 3] = sofa[:, start24 : query_idx + 1].max(axis=1)
        features[:, query_idx, :, 4] = recency[:, query_idx]
        features[:, query_idx, :, 5] = float(query_hours[query_idx])
        features[:, query_idx, :, 6] = recent[:, query_idx]
    return features


def train_logistic_models(
    features: np.ndarray,
    target: np.ndarray,
    query_mask: np.ndarray,
    splits: dict[str, np.ndarray],
    c_grid: list[float],
) -> tuple[list[object], np.ndarray, list[dict]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probabilities = np.full(target.shape, np.nan, dtype=np.float32)
    models = []
    selections = []
    for organ_idx, organ in enumerate(ORGAN_NAMES):
        train_mask = query_mask[splits["train"]]
        val_mask = query_mask[splits["val"]]
        x_train = features[splits["train"], :, organ_idx, :][train_mask]
        y_train = target[splits["train"], :, organ_idx][train_mask]
        x_val = features[splits["val"], :, organ_idx, :][val_mask]
        y_val = target[splits["val"], :, organ_idx][val_mask]
        best_model = None
        best_prc = -float("inf")
        best_c = None
        for c_value in c_grid:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c_value,
                    solver="lbfgs",
                    max_iter=500,
                    random_state=0,
                ),
            )
            model.fit(x_train, y_train)
            val_probability = model.predict_proba(x_val)[:, 1]
            val_prc = binary_auprc(y_val, val_probability)
            if val_prc > best_prc:
                best_model = model
                best_prc = val_prc
                best_c = c_value
        models.append(best_model)
        selections.append({"organ": organ, "C": best_c, "val_auprc": best_prc})
        for split_name, indices in splits.items():
            current_mask = query_mask[indices]
            x_current = features[indices, :, organ_idx, :][current_mask]
            split_probability = np.full(current_mask.shape, np.nan, dtype=np.float32)
            split_probability[current_mask] = best_model.predict_proba(x_current)[:, 1]
            probabilities[indices, :, organ_idx] = split_probability
    return models, probabilities, selections
