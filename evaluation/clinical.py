"""Frozen-checkpoint calibration, operating points and decision curves."""
import numpy as np
import pandas as pd
ORG = ['respiration', 'coagulation', 'liver', 'cardiovascular', 'cns', 'renal']
TH = np.arange(1, 100, dtype=float) / 100

def calibration(d, w, thresholds, out):
    dataset, model = (str(d['dataset']), str(d['model']))
    y, p, mask = (d['target'], d['prob'].astype(float), d['mask'])
    n, q, _ = y.shape
    w = w.astype(float)
    bins = []
    cal = np.zeros((len(w), 7, 2))
    pi = np.broadcast_to(np.arange(n)[:, None], (n, q))
    for oo in range(7):
        if oo < 6:
            yy = y[:, :, oo][mask]
            pp = p[:, :, oo][mask]
            ii = pi[mask]
        else:
            yy = y[mask].ravel()
            pp = p[mask].ravel()
            ii = np.repeat(pi[mask], 6)
        bb = np.minimum((pp * 10).astype(int), 9)
        ix = ii * 10 + bb
        counts = np.bincount(ix, minlength=n * 10).reshape(n, 10)
        yp = np.bincount(ix, weights=yy, minlength=n * 10).reshape(n, 10)
        pr = np.bincount(ix, weights=pp, minlength=n * 10).reshape(n, 10)
        brier = np.bincount(ii, weights=(pp - yy) ** 2, minlength=n)
        nn = counts.sum(axis=1)
        den = w @ nn
        cal[:, oo, 0] = w @ brier / den
        cal[:, oo, 1] = np.abs(w @ pr - w @ yp).sum(axis=1) / den
        for b in range(10):
            ct = counts[:, b].sum()
            bins.append(dict(dataset=dataset, model=model, scope=ORG[oo] if oo < 6 else 'overall', bin=b, count=int(ct), mean_probability=pr[:, b].sum() / ct if ct else np.nan, positive_rate=yp[:, b].sum() / ct if ct else np.nan))
    np.save(out / 'calibration.npy', cal)
    for st in ['specificity_95']:
        threshold = np.array([thresholds[o] for o in range(6)])
        alert = (p >= threshold) & mask[:, :, None]
        true = y.astype(bool) & mask[:, :, None]
        per = [(alert & true).sum(axis=1), (alert & ~true).sum(axis=1), (~alert & ~true & mask[:, :, None]).sum(axis=1), (~alert & true).sum(axis=1)]
        tp, fp, tn, fn = [w @ x for x in per]
        with np.errstate(divide='ignore', invalid='ignore'):
            values = np.stack([tp / (tp + fn), tn / (tn + fp), tp / (tp + fp), tn / (tn + fn), 2 * tp / (2 * tp + fp + fn)], axis=-1)
        alert_any = alert.any(axis=2)
        true_any = true.any(axis=2)
        hours = w @ mask.sum(axis=1)
        fp_count = w @ (alert_any & ~true_any).sum(axis=1)
        burden = 1000 * fp_count / hours
        np.savez_compressed(out / f'clinical_{st}.npz', organ=values, macro=values.mean(axis=1), false_positive_alerts_per_1000_icu_hours=burden, full_counts=np.stack([x[0] for x in [tp, fp, tn, fn]]), full_hours=hours[0])
    pd.DataFrame(bins).to_csv(out / 'calibration_bins.csv', index=False)

def decision_curves(d, out):
    ds, model = (str(d['dataset']), str(d['model']))
    yy = d['target'][d['mask']].astype(bool)
    pp = d['prob'][d['mask']].astype(float)
    dca = []
    organ_nb = []
    for oi, organ in enumerate(ORG):
        yp = yy[:, oi]
        pr = pp[:, oi]
        pos = np.sort(pr[yp])
        neg = np.sort(pr[~yp])
        den = len(pr)
        tp = len(pos) - np.searchsorted(pos, TH, side='left')
        fp = len(neg) - np.searchsorted(neg, TH, side='left')
        nb = tp / den - fp / den * TH / (1 - TH)
        organ_nb.append(nb)
        for ti, th in enumerate(TH):
            dca.append(dict(dataset=ds, model=model, scope=organ, threshold=float(th), net_benefit=float(nb[ti]), tp=int(tp[ti]), fp=int(fp[ti]), n=den))
        for threshold in [0.05, 0.2, 0.5, 0.99]:
            j = int(round(threshold * 100)) - 1
            al = pr >= threshold
            direct = (al & yp).sum() / den - (al & ~yp).sum() / den * threshold / (1 - threshold)
            assert np.isclose(direct, nb[j], rtol=1e-12, atol=1e-12)
    organ_nb = np.asarray(organ_nb)
    for ti, th in enumerate(TH):
        dca.append(dict(dataset=ds, model=model, scope='macro', threshold=float(th), net_benefit=float(organ_nb[:, ti].mean()), tp='', fp='', n=len(yy) * 6))
    for si, scope in enumerate(ORG + ['macro']):
        prevalence = float(yy[:, si].mean()) if si < 6 else float(yy.mean())
        for th in TH:
            for model, nb in [('all', prevalence - (1 - prevalence) * th / (1 - th)), ('none', 0.0)]:
                dca.append(dict(dataset=ds, model=model, scope=scope, threshold=float(th), net_benefit=float(nb), tp='', fp='', n=len(yy) if si < 6 else len(yy) * 6))
    pd.DataFrame(dca).to_csv(out / 'dca_curves.csv', index=False)
