"""Synthetic CPU forward, backward, effective update and historical skip parity."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from models.network import OrganModel, PARAMETERS


def main():
    torch.manual_seed(101)
    torch.set_num_threads(2)
    value = torch.randn(2, 72, 38)
    mask = torch.randint(2, value.shape).float()
    value = value * mask
    target = torch.randint(2, (2,68,6)).float()
    for name, expected in PARAMETERS.items():
        model = OrganModel(name)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert count == expected, (name, count, expected)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        logits = model(value, mask)
        assert logits.shape == target.shape and torch.isfinite(logits).all()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
        grads = [p for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(p.grad).all() for p in grads)
        p = next(p for p in grads if torch.count_nonzero(p.grad))
        before = p.detach().clone()
        optimizer.step()
        assert not torch.equal(before, p)
        print(name, count, tuple(logits.shape), "updated")
    # Logistic regressions use seven organ-specific descriptors and one intercept.
    import numpy as np
    from models.sofa_trend import train_logistic_models
    rng = np.random.default_rng(101)
    trend = rng.normal(size=(8, 68, 6, 7))
    labels = rng.integers(0, 2, size=(8, 68, 6))
    splits = dict(train=np.arange(4), val=np.arange(4, 6), test=np.arange(6, 8))
    estimators, _, _ = train_logistic_models(trend, labels, np.ones((8,68), bool), splits, [1.])
    count = sum(est[-1].coef_.size + est[-1].intercept_.size for est in estimators)
    assert count == 48
    print("sofa_lr", count, "fitted")

    historical = OrganModel("toq").eval()
    historical.encoder.disable_feature_transformer = True
    released = OrganModel("no_feature_transformer").eval()
    keep = {k:v for k,v in historical.state_dict().items()
            if not k.startswith("encoder.feature_transformer.")}
    released.load_state_dict(keep, strict=True)
    with torch.no_grad():
        torch.testing.assert_close(historical(value,mask), released(value,mask), rtol=0, atol=0)
    print("Historical skip switch and omitted layers agree.")


if __name__ == "__main__":
    main()
