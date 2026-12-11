"""Figures and summary table: summer 2023 against 2020-2022.

Usage:
    uv run scripts/plot_prefire.py

Only Sentinel-2 dates covering the whole AOI are used: on single-tile dates only the
eastern part is seen, and its NDMI is systematically lower.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

S2_CSV = "data/processed/s2_timeseries.csv"
ERA5_CSV = "data/processed/era5land_daily.csv"
OUT_DIR = Path("reports")
FULL_TILES = "35TLF+35TMF"
MIN_FULL_FRACTION = 0.85
WINDOW = ("07-10", "08-18")  # last weeks before the fire
FIRE_YEAR = 2023
FIRE_START = pd.Timestamp("2023-08-19")
RED, GREY = "#c8442f", "#9a9a9a"


def add_calendar(df):
    """Map every year onto 2023 so the summers share one x axis."""
    df["year"] = df["date"].dt.year
    df["day"] = pd.to_datetime("2023-" + df["date"].dt.strftime("%m-%d"))
    return df


def plot_panels(df, panels, title, path, markers):
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.5 * len(panels)), sharex=True)
    for ax, (col, label) in zip(axes, panels):
        for year, g in df.dropna(subset=[col]).groupby("year"):
            color = RED if year == FIRE_YEAR else GREY
            ax.plot(g["day"], g[col], color=color, lw=2 if year == FIRE_YEAR else 1.2,
                    marker="o" if markers else None, ms=4)
            ax.annotate(str(year), (g["day"].iloc[-1], g[col].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=color)
        ax.axvline(FIRE_START, color=RED, ls=":", lw=1)
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(title, fontsize=10, loc="left")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def in_window(df):
    md = df["date"].dt.strftime("%m-%d")
    return df[(md >= WINDOW[0]) & (md <= WINDOW[1])]


def main():
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    s2 = add_calendar(pd.read_csv(S2_CSV, parse_dates=["date"]).sort_values("date"))
    s2 = s2[(s2["tiles"] == FULL_TILES) & (s2["valid_fraction"] >= MIN_FULL_FRACTION)]
    plot_panels(s2, [("ndmi_mean", "NDMI"), ("ndvi_mean", "NDVI")],
                "Sentinel-2, mean over the burned area (full-coverage dates)",
                OUT_DIR / "figures/prefire_ndmi_ndvi.png", markers=True)
    summary = in_window(s2).groupby("year").agg(
        s2_dates=("ndmi_mean", "size"), ndmi=("ndmi_mean", "mean"), ndvi=("ndvi_mean", "mean"))

    if Path(ERA5_CSV).exists():
        era = add_calendar(pd.read_csv(ERA5_CSV, parse_dates=["date"]).sort_values("date"))
        era["vpd_7d"] = era.groupby("year")["vpd_12utc_kpa"].transform(lambda s: s.rolling(7, min_periods=4).mean())
        era["rain_cum"] = era.groupby("year")["precip_mm"].cumsum()
        plot_panels(era, [("vpd_7d", "VPD 12 UTC, 7-day mean (kPa)"),
                          ("swvl2", "Soil moisture 7-28 cm (m³/m³)"),
                          ("rain_cum", "Rain since 1 May (mm)")],
                    "ERA5-Land, mean over the burned area",
                    OUT_DIR / "figures/prefire_era5.png", markers=False)
        summary = summary.join(in_window(era).groupby("year").agg(
            vpd_kpa=("vpd_12utc_kpa", "mean"), t2m_12utc_c=("t2m_12utc_c", "mean"),
            swvl2=("swvl2", "mean"), rain_mm=("precip_mm", "sum")))
        summary["rain_since_1may_mm"] = era.groupby("year")["precip_mm"].sum()

    summary = summary.round(3)
    summary.to_csv(OUT_DIR / "prefire_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
