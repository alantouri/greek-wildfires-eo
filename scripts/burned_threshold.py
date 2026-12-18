"""Baseline burned-area mask: a single RBR threshold, evaluated leave-one-fire-out.

Usage:
    uv run scripts/burned_threshold.py

For each fire, the threshold is the one with the best F1 on the other three fires, so the
held-out fire is never used to choose it (the same rule the U-Net will follow).
Labels: inside the Copernicus EMS burned area = 1, rest of the 2 km margin = 0.
Pixels in an exclusion area (older fires) or without RBR are ignored.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask

import fires

THRESHOLDS = np.round(np.arange(0.02, 0.40, 0.01), 2)


def load(name):
    """RBR, labels and valid-pixel mask on the RBR grid of one fire."""
    fire = fires.get(name)
    with rasterio.open(fire["processed"] / "rbr.tif") as src:
        rbr, profile = src.read(1), src.profile
    shape, transform = rbr.shape, profile["transform"]
    label = geometry_mask([fires.read_aoi(fire, profile["crs"])], out_shape=shape, transform=transform, invert=True)
    valid = np.isfinite(rbr)
    if "exclude" in fire:
        old = gpd.read_file(fire["exclude"]).to_crs(profile["crs"]).union_all()
        valid &= geometry_mask([old], out_shape=shape, transform=transform)
    return fire, rbr, label, valid, profile


def counts(rbr, label, valid):
    """True positives, false positives and false negatives for every threshold."""
    burned, unburned = np.sort(rbr[valid & label]), np.sort(rbr[valid & ~label])
    tp = burned.size - np.searchsorted(burned, THRESHOLDS, side="right")
    fp = unburned.size - np.searchsorted(unburned, THRESHOLDS, side="right")
    return np.stack([tp, fp, burned.size - tp], axis=1)


def scores(tp, fp, fn):
    return {"iou": tp / (tp + fp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn)}


def main():
    data = {name: load(name) for name in fires.FIRES}
    tallies = {name: counts(rbr, label, valid) for name, (_, rbr, label, valid, _) in data.items()}

    rows = []
    for name, (fire, rbr, label, valid, profile) in data.items():
        others = sum(t for n, t in tallies.items() if n != name)
        best = int(np.argmax(scores(*others.T)["f1"]))
        tp, fp, fn = tallies[name][best]
        rows.append({"fire": name, "threshold": THRESHOLDS[best], **scores(tp, fp, fn)})

        mask = np.where(valid, rbr > THRESHOLDS[best], 255).astype("uint8")  # 255 = no data
        profile.update(dtype="uint8", nodata=255)
        with rasterio.open(fire["processed"] / "burned_threshold.tif", "w", **profile) as dst:
            dst.write(mask, 1)

    table = pd.DataFrame(rows).round(3)
    table.to_csv("reports/burned_threshold.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
