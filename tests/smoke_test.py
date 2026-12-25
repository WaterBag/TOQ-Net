"""Check Table S3 and exercise training, prediction and fixed evaluation on CPU."""
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_preparation.prepare import FEATURES
from evaluation import fixed, predict
from models.sofa_trend import trend_inputs
from training import train


# Reported, registered and connected parameters from Supplementary Table S3.
COUNTS = {
    "sofa_lr": (48, None, None),
    "gru": (34631, 34631, 34566),
    "matched_gru": (262181, 262181, 261993),
    "iocmt": (67587, 67587, 67522),
    "concare": (598189, 598189, 598124),
    "no_feature_transformer": (162437, 262405, 37057),
    "no_query": (262218, 262218, 141063),
    "toq": (262405, 262405, 137025),
}


def check_networks():
    import torch
    from models.network import OrganModel, PARAMETERS

    torch.set_num_threads(2)
    torch.manual_seed(101)
    mask = torch.randint(2, (2, 72, 38)).float()
    value = torch.randn_like(mask) * mask
    target = torch.randint(2, (2, 68, 6)).float()
    assert set(PARAMETERS) == set(COUNTS) - {"sofa_lr"}
    print("model reported registered connected")
    for name in PARAMETERS:
        torch.manual_seed(101)
        model = OrganModel(name)
        params = [p for p in model.parameters() if p.requires_grad]
        registered = sum(p.numel() for p in params)
        reported = registered
        if name == "no_feature_transformer":
            layers = model.encoder.feature_transformer.layers
            assert len(layers) == 2
            reported -= sum(p.numel() for p in layers.parameters())
            torch.manual_seed(101)
            original = OrganModel("toq")
            torch.testing.assert_close(model.state_dict(), original.state_dict(), rtol=0, atol=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        logits = model(value, mask)
        assert logits.shape == target.shape and torch.isfinite(logits).all()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
        grads = [p for p in params if p.grad is not None]
        connected = sum(p.numel() for p in grads)
        counts = reported, registered, connected
        assert counts == COUNTS[name] and reported == PARAMETERS[name], (name, counts)
        assert all(torch.isfinite(p.grad).all() for p in grads)
        if name == "no_feature_transformer":
            assert all(p.grad is None for p in layers.parameters())
        p = next(p for p in grads if torch.count_nonzero(p.grad))
        before = p.detach().clone()
        optimizer.step()
        assert not torch.equal(before, p)
        print(name, *counts)


def run_cli(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


def check_pipeline(directory, name):
    rng = np.random.default_rng(101)
    mask = rng.random((8, 72, 38)) < .8
    data = dict(dataset="mimic", features=FEATURES, ids=np.arange(8),
                train=np.arange(4), val=np.arange(4, 6), test=np.arange(6, 8),
                value=rng.normal(size=mask.shape).astype(np.float32) * mask, mask=mask,
                followup=np.array([72., 68., 72., 71.5, 72., 67.5, 72., 61.]),
                sofa=rng.integers(0, 5, (8, 72, 6), dtype=np.int8),
                trend_sofa=rng.integers(0, 5, (8, 72, 6), dtype=np.int8))
    packet = directory / "synthetic.npz"
    np.savez(packet, **data)
    lr = name == "sofa_lr"
    checkpoint = directory / ("model.joblib" if lr else "model.pt")
    # Exercise the real serializers while keeping weights and predictions in memory.
    if lr:
        library, writer = joblib, "dump"
    else:
        import torch
        library, writer = torch, "save"
    serialize, deserialize = getattr(library, writer), library.load
    buffer = BytesIO()

    def save(state, path):
        assert path == checkpoint
        buffer.seek(0)
        buffer.truncate()
        serialize(state, buffer)

    with patch.object(library, writer, save):
        run_cli(train, "--packet", packet, "--model", name, "--output", checkpoint, "--device", "cpu")
    content = buffer.getvalue()
    assert content and not checkpoint.exists()
    if lr:
        estimators = deserialize(BytesIO(content))["estimators"]
        count = sum(est[-1].coef_.size + est[-1].intercept_.size for est in estimators)
        assert len(estimators) == 6 and (count, None, None) == COUNTS[name]
        print(name, count, "-", "-")
    else:
        state = deserialize(BytesIO(content), map_location="cpu", weights_only=True)
        assert 1 <= state["epoch"] <= 80 and np.isfinite(state["validation_ap"])

    predictions = {}
    save_npz = np.savez
    original_open = Path.open

    def save_prediction(path, **arrays):
        stream = BytesIO()
        save_npz(stream, **arrays)
        predictions[path] = stream.getvalue()

    def open_file(path, *args, **kwargs):
        if path == checkpoint:
            return BytesIO(content)
        return original_open(path, *args, **kwargs)

    def load(path, **kwargs):
        assert path == checkpoint
        return deserialize(BytesIO(content), **kwargs)

    def read(path):
        return fixed.read_prediction(BytesIO(predictions[path]))

    for split in ("val", "test"):
        output = directory / (split + ".npz")
        with patch.object(library, "load", load), patch.object(Path, "open", open_file), \
                patch.object(np, "savez", save_prediction):
            run_cli(predict, "--packet", packet, "--checkpoint", checkpoint, "--split", split,
                    "--device", "cpu", "--output", output)
        result = read(output)
        assert not output.exists() and result["prob"].shape == (2, 68, 6)
        ix = data[split]
        expected = data["sofa"][ix, 4:] > data["sofa"][ix, :-4]
        np.testing.assert_array_equal(result["target"], expected)
        if lr:
            features = trend_inputs(data, 4)[ix]
            for organ, estimator in enumerate(estimators):
                expected = estimator.predict_proba(features[:, :, organ].reshape(-1, 7))[:, 1]
                np.testing.assert_allclose(result["prob"][:, :, organ].ravel(), expected, rtol=1e-6)

    out = directory / name
    reader = fixed.read_prediction
    with patch.object(fixed, "read_prediction", lambda path: reader(BytesIO(predictions[path]))):
        run_cli(fixed, "--prediction", directory / "test.npz", "--validation", directory / "val.npz",
                "--out-dir", out)
    summary = pd.read_csv(out / "discrimination.csv")
    assert len(summary) == 16 and np.isfinite(summary.full).all()
    assert len(pd.read_csv(out / "thresholds.csv")) == 6
    assert np.load(out / "calibration.npy").shape == (1001, 7, 2)
    print(name, "CPU train + predict (val, test) + fixed evaluation passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        check_pipeline(Path(tmp), "sofa_lr")
        check_networks()
        check_pipeline(Path(tmp), "toq")
