"""Stay-paired organ-query attention on the full development cohort."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from models.network import OrganModel
from data_preparation.targets import point_targets

ORGAN_NAMES = ["respiration", "coagulation", "liver", "cardiovascular", "cns", "renal"]


ORGAN_FEATURE_CANDIDATES = {
    "respiration": ["pao2fio2", "po2", "fio2", "spo2fio2", "spo2", "orig_vent"],
    "coagulation": ["platelet"],
    "liver": ["bilirubin_total"],
    "cardiovascular": ["map", "orig_norepinephrine", "orig_epinephrine", "orig_dopamine", "orig_dobutamine"],
    "cns": ["gcs"],
    "renal": ["creatinine", "orig_urineoutput"],
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def matched_organ_features(feature_names: list[str], organ_names: list[str]) -> tuple[dict[str, list[int]], dict[str, list[str]]]:
    lower_to_idx = {name.lower(): idx for idx, name in enumerate(feature_names)}
    matched: dict[str, list[int]] = {}
    missing: dict[str, list[str]] = {}
    for organ in organ_names:
        candidates = ORGAN_FEATURE_CANDIDATES[organ]
        idxs = []
        missing_names = []
        for name in candidates:
            idx = lower_to_idx.get(name.lower())
            if idx is None:
                missing_names.append(name)
            else:
                idxs.append(idx)
        if not idxs:
            raise ValueError(f"No matched SOFA-related feature found for organ={organ}; candidates={candidates}")
        matched[organ] = idxs
        missing[organ] = missing_names
    return matched, missing


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True)
    means = draws.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0 or np.allclose(values, 0.0):
        return float("nan")
    return float(stats.wilcoxon(values, zero_method="wilcox", alternative="two-sided").pvalue)


def summarize_corresponding_vs_other(
    organ_names: list[str],
    feature_names: list[str],
    organ_feature_idx: dict[str, list[int]],
    stay_diffs: dict[str, list[float]],
    query_counts: dict[str, int],
    n_boot: int,
    seed: int,
) -> list[dict]:
    rows = []
    all_idx = np.arange(len(feature_names))
    for organ in organ_names:
        values = np.asarray(stay_diffs[organ], dtype=float)
        ci_low, ci_high = bootstrap_ci(values, n_boot=n_boot, seed=seed)
        other_n = int(len(np.setdiff1d(all_idx, np.asarray(organ_feature_idx[organ]))))
        rows.append(
            {
                "organ": organ,
                "matched_features": "|".join(feature_names[idx] for idx in organ_feature_idx[organ]),
                "n_matched_features": len(organ_feature_idx[organ]),
                "n_other_features": other_n,
                "n_effective_stays": int(values.size),
                "n_effective_queries": int(query_counts[organ]),
                "mean_attention_difference": float(np.nanmean(values)) if values.size else float("nan"),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "wilcoxon_signed_rank_p": wilcoxon_p(values),
            }
        )
    return rows


def summarize_positive_vs_negative(
    organ_names: list[str],
    feature_names: list[str],
    organ_feature_idx: dict[str, list[int]],
    paired_pos: dict[str, list[float]],
    paired_neg: dict[str, list[float]],
    pos_query_counts: dict[str, int],
    neg_query_counts: dict[str, int],
    pos_stay_counts: dict[str, int],
    neg_stay_counts: dict[str, int],
    n_boot: int,
    seed: int,
) -> list[dict]:
    rows = []
    for organ in organ_names:
        pos = np.asarray(paired_pos[organ], dtype=float)
        neg = np.asarray(paired_neg[organ], dtype=float)
        diff = pos - neg
        ci_low, ci_high = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "organ": organ,
                "matched_features": "|".join(feature_names[idx] for idx in organ_feature_idx[organ]),
                "label1_mean_attention_paired_stays": float(np.nanmean(pos)) if pos.size else float("nan"),
                "label0_mean_attention_paired_stays": float(np.nanmean(neg)) if neg.size else float("nan"),
                "positive_minus_negative": float(np.nanmean(diff)) if diff.size else float("nan"),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "wilcoxon_signed_rank_p": wilcoxon_p(diff),
                "n_paired_stays": int(diff.size),
                "n_positive_query_times": int(pos_query_counts[organ]),
                "n_negative_query_times": int(neg_query_counts[organ]),
                "n_stays_with_positive_queries": int(pos_stay_counts[organ]),
                "n_stays_with_negative_queries": int(neg_stay_counts[organ]),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('packet', 'checkpoint', 'out-dir'):
        parser.add_argument('--'+option, required=True, type=Path)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--n-bootstrap', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=20260708)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    cfg = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (cfg['model'], cfg['horizon']) != ('toq', 4):
        raise ValueError('Expected primary TOQ-Net checkpoint')
    model = OrganModel().to(args.device).eval()
    model.load_state_dict(cfg['state'])
    with np.load(args.packet) as z:
        if str(z['dataset']) != 'mimic':
            raise ValueError('Expected full MIMIC cohort')
        feature_names = list(z['features'])
        x, m = z['value'], z['mask']
        targets, masks = point_targets(z['sofa'], z['followup'], 4)
    organ_names = ORGAN_NAMES
    matched, _ = matched_organ_features(feature_names, organ_names)
    out_dir = args.out_dir
    stay_diffs = {organ: [] for organ in organ_names}
    query_counts = {organ: 0 for organ in organ_names}
    paired_pos = {organ: [] for organ in organ_names}
    paired_neg = {organ: [] for organ in organ_names}
    pos_query_counts = {organ: 0 for organ in organ_names}
    neg_query_counts = {organ: 0 for organ in organ_names}
    pos_stay_counts = {organ: 0 for organ in organ_names}
    neg_stay_counts = {organ: 0 for organ in organ_names}
    all_feature_idx = np.arange(len(feature_names))


    out_dir.mkdir(parents=True, exist_ok=True)
    attention_sum = np.zeros((6, len(feature_names)), dtype=float)
    n_queries = 0
    with torch.no_grad():
        for start in range(0, len(x), args.eval_batch_size):
            batch = slice(start, start + args.eval_batch_size)
            _, weights = model(torch.from_numpy(x[batch]).to(args.device),
                               torch.from_numpy(m[batch]).float().to(args.device),
                               return_attention=True)
            att = weights.cpu().numpy()
            target, valid = targets[batch], masks[batch]
            attention_sum += att[valid].astype(float).sum(axis=0)
            n_queries += int(valid.sum())
            for local_i in range(att.shape[0]):
                valid_q = valid[local_i]
                if not valid_q.any():
                    continue
                for organ_idx, organ in enumerate(organ_names):
                    corr_idx = np.asarray(matched[organ], dtype=int)
                    other_idx = np.setdiff1d(all_feature_idx, corr_idx)
                    organ_att = att[local_i, valid_q, organ_idx, :]
                    corr_mean = organ_att[:, corr_idx].mean(axis=1)
                    other_mean = organ_att[:, other_idx].mean(axis=1)
                    stay_diffs[organ].append(float((corr_mean - other_mean).mean()))
                    query_counts[organ] += int(valid_q.sum())

                    labels = target[local_i, valid_q, organ_idx] > 0.5
                    pos_query_counts[organ] += int(labels.sum())
                    neg_query_counts[organ] += int((~labels).sum())
                    has_pos = bool(labels.any())
                    has_neg = bool((~labels).any())
                    if has_pos:
                        pos_stay_counts[organ] += 1
                    if has_neg:
                        neg_stay_counts[organ] += 1
                    if has_pos and has_neg:
                        paired_pos[organ].append(float(corr_mean[labels].mean()))
                        paired_neg[organ].append(float(corr_mean[~labels].mean()))

    result = dict(mean_attention=(attention_sum / n_queries).tolist(),
                  feature_names=feature_names, valid_queries=n_queries)
    (out_dir / "mean_attention.json").write_text(json.dumps(result), encoding="utf-8")
    rows_a = summarize_corresponding_vs_other(
        organ_names,
        feature_names,
        matched,
        stay_diffs,
        query_counts,
        n_boot=args.n_bootstrap,
        seed=args.bootstrap_seed,
    )
    rows_b = summarize_positive_vs_negative(
        organ_names,
        feature_names,
        matched,
        paired_pos,
        paired_neg,
        pos_query_counts,
        neg_query_counts,
        pos_stay_counts,
        neg_stay_counts,
        n_boot=args.n_bootstrap,
        seed=args.bootstrap_seed,
    )

    write_csv(out_dir / "organ_query_attention_corresponding_vs_other.csv", rows_a)
    write_csv(out_dir / "organ_query_attention_positive_vs_negative.csv", rows_b)

if __name__ == "__main__":
    main()
