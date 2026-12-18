"""Figures and summary table: the fire year against the baseline years.

Usage:
    uv run scripts/plot_prefire.py --fire evros2023

Only Sentinel-2 dates where most of the AOI is clear are used (fires.MIN_CLEAR), so that
every date describes the whole area and not only the part covered by one tile.
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import fires
from style import FIRE, INK, MUTED, NEUTRAL, fire_label


def add_calendar(df, year):
    """Map every year onto the fire year so the summers share one x axis."""
    df["year"] = df["date"].dt.year
    df["day"] = pd.to_datetime(f"{year}-" + df["date"].dt.strftime("%m-%d"))
    return df


def plot_panels(df, fire, panels, title, path, markers):
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.6 * len(panels)), sharex=True)
    start = pd.Timestamp(fire["start"])
    w0, w1 = (pd.Timestamp(f"{fire['year']}-{d}") for d in fire["window"])
    for ax, (col, label) in zip(axes, panels):
        data = df.dropna(subset=[col])
        base = sorted(y for y in data["year"].unique() if y != fire["year"])
        ax.axvspan(w0, w1 + pd.Timedelta(days=1), color=NEUTRAL, lw=0)
        for year, g in data.groupby("year"):
            is_fire = year == fire["year"]
            ax.plot(g["day"], g[col], color=FIRE if is_fire else INK, lw=1.6 if is_fire else 0.5,
                    marker="o" if markers else None, ms=2.5 if is_fire else 1.2, zorder=3 if is_fire else 2,
                    label=str(year) if is_fire else f"{base[0]}-{base[-1]}" if year == base[0] else None)
        ax.axvline(start, color=FIRE, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(label)
    axes[0].text(start, 1.02, " fire starts", transform=axes[0].get_xaxis_transform(), color=FIRE, ha="center", va="bottom")
    axes[0].text(w0, 1.02, "compared window", transform=axes[0].get_xaxis_transform(),
                 color=MUTED, va="bottom", fontsize=8)
    axes[0].legend(loc="best", handlelength=1.5)
    fig.suptitle(f"{fire_label(fire['name'])}: {title}", x=0.01, ha="left", fontsize=12, fontweight="bold")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def in_window(df, window):
    md = df["date"].dt.strftime("%m-%d")
    return df[(md >= window[0]) & (md <= window[1])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)
    fig_dir = fire["reports"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    s2 = add_calendar(pd.read_csv(fire["processed"] / "s2_timeseries.csv", parse_dates=["date"]), fire["year"])
    s2 = s2[(s2["valid_fraction"] >= fires.MIN_CLEAR) & s2["year"].isin(fire["years"])].sort_values("date")
    plot_panels(s2, fire, [("ndmi_mean", "NDMI, vegetation moisture"), ("ndvi_mean", "NDVI, vegetation greenness")],
                "vegetation from Sentinel-2, mean over the burned area", fig_dir / "prefire_ndmi_ndvi.png", markers=True)
    summary = in_window(s2, fire["window"]).groupby("year").agg(
        s2_dates=("ndmi_mean", "size"), ndmi=("ndmi_mean", "mean"), ndvi=("ndvi_mean", "mean"))

    era5_csv = fire["processed"] / "era5land_daily.csv"
    if era5_csv.exists():
        era = add_calendar(pd.read_csv(era5_csv, parse_dates=["date"]), fire["year"]).sort_values("date")
        era = era[era["year"].isin(fire["years"])]
        era["vpd_7d"] = era.groupby("year")["vpd_12utc_kpa"].transform(lambda s: s.rolling(7, min_periods=4).mean())
        era["rain_cum"] = era.groupby("year")["precip_mm"].cumsum()
        plot_panels(era, fire, [("vpd_7d", "Vapour pressure deficit at 12 UTC, 7-day mean (kPa)"),
                                ("swvl2", "Soil moisture 7-28 cm (m³/m³)"),
                                ("rain_cum", "Rain since 1 May (mm)")],
                    "weather from ERA5-Land, mean over the burned area", fig_dir / "prefire_era5.png", markers=False)
        summary = summary.join(in_window(era, fire["window"]).groupby("year").agg(
            vpd_kpa=("vpd_12utc_kpa", "mean"), t2m_12utc_c=("t2m_12utc_c", "mean"),
            swvl2=("swvl2", "mean"), rain_mm=("precip_mm", "sum")))
        summary["rain_since_1may_mm"] = era.groupby("year")["precip_mm"].sum()

    summary = summary.round(3)
    summary.to_csv(fire["reports"] / "prefire_summary.csv")
    print(f"Window {fire['window'][0]} to {fire['window'][1]}\n{summary.to_string()}")


if __name__ == "__main__":
    main()
