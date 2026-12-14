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

RED, GREY = "#c8442f", "#9a9a9a"


def add_calendar(df, year):
    """Map every year onto the fire year so the summers share one x axis."""
    df["year"] = df["date"].dt.year
    df["day"] = pd.to_datetime(f"{year}-" + df["date"].dt.strftime("%m-%d"))
    return df


def plot_panels(df, fire, panels, title, path, markers):
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.5 * len(panels)), sharex=True)
    for ax, (col, label) in zip(axes, panels):
        for year, g in df.dropna(subset=[col]).groupby("year"):
            color = RED if year == fire["year"] else GREY
            ax.plot(g["day"], g[col], color=color, lw=2 if year == fire["year"] else 1.2,
                    marker="o" if markers else None, ms=4)
            ax.annotate(str(year), (g["day"].iloc[-1], g[col].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=color)
        ax.axvline(pd.Timestamp(fire["start"]), color=RED, ls=":", lw=1)
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(title, fontsize=10, loc="left")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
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
    plot_panels(s2, fire, [("ndmi_mean", "NDMI"), ("ndvi_mean", "NDVI")],
                "Sentinel-2, mean over the burned area", fig_dir / "prefire_ndmi_ndvi.png", markers=True)
    summary = in_window(s2, fire["window"]).groupby("year").agg(
        s2_dates=("ndmi_mean", "size"), ndmi=("ndmi_mean", "mean"), ndvi=("ndvi_mean", "mean"))

    era5_csv = fire["processed"] / "era5land_daily.csv"
    if era5_csv.exists():
        era = add_calendar(pd.read_csv(era5_csv, parse_dates=["date"]), fire["year"]).sort_values("date")
        era = era[era["year"].isin(fire["years"])]
        era["vpd_7d"] = era.groupby("year")["vpd_12utc_kpa"].transform(lambda s: s.rolling(7, min_periods=4).mean())
        era["rain_cum"] = era.groupby("year")["precip_mm"].cumsum()
        plot_panels(era, fire, [("vpd_7d", "VPD 12 UTC, 7-day mean (kPa)"),
                                ("swvl2", "Soil moisture 7-28 cm (m³/m³)"),
                                ("rain_cum", "Rain since 1 May (mm)")],
                    "ERA5-Land, mean over the burned area", fig_dir / "prefire_era5.png", markers=False)
        summary = summary.join(in_window(era, fire["window"]).groupby("year").agg(
            vpd_kpa=("vpd_12utc_kpa", "mean"), t2m_12utc_c=("t2m_12utc_c", "mean"),
            swvl2=("swvl2", "mean"), rain_mm=("precip_mm", "sum")))
        summary["rain_since_1may_mm"] = era.groupby("year")["precip_mm"].sum()

    summary = summary.round(3)
    summary.to_csv(fire["reports"] / "prefire_summary.csv")
    print(f"Window {fire['window'][0]} to {fire['window'][1]}\n{summary.to_string()}")


if __name__ == "__main__":
    main()
