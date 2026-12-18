"""U-Net burned-area mask with MC dropout, evaluated leave-one-fire-out.

Usage:
    uv run scripts/unet.py # all four folds
    uv run scripts/unet.py --test evia2021 # one fold

For each fire, a U-Net is trained on the other three and applied to it. Input: the 8-band
pre/post composite (s2_composite.py). Labels and scores as in burned_threshold.py, so the two
methods are compared on the same pixels. Uncertainty: dropout kept on at prediction time
(MC dropout), the spread of the predictions per pixel is saved next to their mean.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

import fires
from burned_threshold import load as load_labels
from burned_threshold import scores

CHIP = 128  # px, training patch (2.56 km)
TILE = 256  # px, prediction tile
STEPS, EPOCHS, BATCH = 200, 15, 16
DROPOUT = 0.2
MC_PASSES = 10
NODATA = 255


def load(name):
    fire, _, label, valid, profile = load_labels(name)
    with rasterio.open(fire["processed"] / "s2_prepost.tif") as src:
        x = src.read()
    valid &= np.isfinite(x).all(axis=0)
    y = np.where(valid, label, NODATA).astype("uint8")
    return fire, np.nan_to_num(x), y, profile


def build_model():
    """U-Net with a ResNet-18 encoder and dropout after every decoder block."""
    model = smp.Unet("resnet18", encoder_weights="imagenet", in_channels=8, classes=1)
    model.mc = False
    for block in model.decoder.blocks:
        block.register_forward_hook(lambda m, i, out: F.dropout2d(out, DROPOUT, training=model.training or model.mc))
    return model


def sample_chips(data, rng):
    """Random chips from the training fires, skipping those that are mostly no data."""
    xs, ys = [], []
    while len(xs) < BATCH:
        _, x, y = data[rng.integers(len(data))]
        r, c = rng.integers(y.shape[0] - CHIP), rng.integers(y.shape[1] - CHIP)
        cy = y[r:r + CHIP, c:c + CHIP]
        if (cy != NODATA).mean() > 0.5:
            xs.append(x[:, r:r + CHIP, c:c + CHIP])
            ys.append(cy)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def train(data, mean, std):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = [(n, (x - mean) / std, y) for n, x, y in data]
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for _ in range(STEPS):
            x, y = sample_chips(data, rng)
            logits = model(x)[:, 0]
            known = y != NODATA
            loss = F.binary_cross_entropy_with_logits(logits[known], y[known].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}/{EPOCHS}: loss {total / STEPS:.3f}")
    return model


@torch.no_grad()
def predict(model, x):
    """Mean and standard deviation of MC_PASSES dropout predictions, tile by tile."""
    model.eval()
    model.mc = True
    _, h, w = x.shape
    mean, std = np.zeros((h, w), "float32"), np.zeros((h, w), "float32")
    for r in range(0, h, TILE):
        for c in range(0, w, TILE):
            tile = torch.from_numpy(x[None, :, r:r + TILE, c:c + TILE])
            th, tw = tile.shape[-2:]
            tile = F.pad(tile, (0, -tw % 32, 0, -th % 32))  # U-Net needs multiples of 32
            p = torch.stack([torch.sigmoid(model(tile))[0, 0, :th, :tw] for _ in range(MC_PASSES)])
            mean[r:r + th, c:c + tw], std[r:r + th, c:c + tw] = p.mean(0), p.std(0)
    return mean, std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", nargs="+", choices=fires.FIRES, default=list(fires.FIRES))
    test_fires = parser.parse_args().test
    data = {name: load(name) for name in fires.FIRES}

    rows = []
    for name in test_fires:
        print(f"Test fire: {name}")
        train_data = [(n, x, y) for n, (_, x, y, _) in data.items() if n != name]
        pixels = np.concatenate([x[:, y != NODATA] for _, x, y in train_data], axis=1)
        mean, std = pixels.mean(axis=1)[:, None, None], pixels.std(axis=1)[:, None, None]
        model = train(train_data, mean, std)

        fire, x, y, profile = data[name]
        prob, spread = predict(model, ((x - mean) / std).astype("float32"))
        known = y != NODATA
        pred, truth = prob[known] > 0.5, y[known] == 1
        tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
        rows.append({"fire": name, **scores(tp, fp, fn)})

        profile.update(dtype="float32", count=2, nodata=np.nan)
        with rasterio.open(fire["processed"] / "burned_unet.tif", "w", **profile) as dst:
            dst.write(np.where(known, [prob, spread], np.nan).astype("float32"))
            dst.descriptions = ("probability", "mc_dropout_std")

    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    out = Path("reports/burned_unet.csv")
    if out.exists():  # keep folds from earlier runs
        table = pd.concat([pd.read_csv(out).query("fire not in @test_fires"), table])
    table.sort_values("fire").to_csv(out, index=False)


if __name__ == "__main__":
    main()
