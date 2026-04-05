# task4_charts.py
# TrendPulse - Task 4: Visualise analysis results using Matplotlib
# Author: [dharanidharan]
# Description: Loads the cleaned CSV from Task 2 and produces 8 charts
#              saved as a single multi-page PDF and individual PNGs in
#              data/charts/. No display window is opened (backend = Agg).

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime

# Use non-interactive backend — safe for servers and scripts
matplotlib.use("Agg")


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DATA_DIR   = "data"
CHARTS_DIR = os.path.join(DATA_DIR, "charts")

# Colour palette — one accent per category, neutral greys for structure
CATEGORY_COLOURS = {
    "technology":    "#4C9BE8",
    "worldnews":     "#E8734C",
    "sports":        "#4CCF8A",
    "science":       "#B44CE8",
    "entertainment": "#E8C84C",
}
NEUTRAL_DARK  = "#1C2230"
NEUTRAL_MID   = "#4A5568"
NEUTRAL_LIGHT = "#EDF2F7"
ACCENT        = "#4C9BE8"

# Global style settings applied to every chart
STYLE = {
    "figure.facecolor":  NEUTRAL_DARK,
    "axes.facecolor":    "#242D3D",
    "axes.edgecolor":    "#3A4558",
    "axes.labelcolor":   "#CBD5E0",
    "axes.titlecolor":   "#F7FAFC",
    "axes.titlesize":    13,
    "axes.labelsize":    10,
    "axes.grid":         True,
    "grid.color":        "#2D3748",
    "grid.linewidth":    0.8,
    "xtick.color":       "#A0AEC0",
    "ytick.color":       "#A0AEC0",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "text.color":        "#E2E8F0",
    "legend.facecolor":  "#2D3748",
    "legend.edgecolor":  "#4A5568",
    "legend.fontsize":   9,
    "font.family":       "monospace",
    "savefig.dpi":       150,
    "savefig.bbox":      "tight",
    "savefig.facecolor": NEUTRAL_DARK,
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def apply_style():
    plt.rcParams.update(STYLE)


def label_bars(ax, bars, fmt="{:.0f}", color="#F7FAFC", fontsize=8, pad=3):
    """Annotates each bar in a bar chart with its value."""
    for bar in bars:
        height = bar.get_height()
        if height == 0:
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, pad),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize, color=color,
        )


def watermark(fig):
    """Adds a subtle TrendPulse watermark to the figure."""
    fig.text(
        0.99, 0.01, "TrendPulse",
        ha="right", va="bottom",
        fontsize=7, color="#4A5568", style="italic",
    )


def save_fig(fig, pdf, name):
    """Saves figure to PDF (multi-page) and as a standalone PNG."""
    pdf.savefig(fig)
    path = os.path.join(CHARTS_DIR, f"{name}.png")
    fig.savefig(path)
    print(f"  Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

def load_data():
    pattern = os.path.join(DATA_DIR, "cleaned_trends_*.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No cleaned CSV in '{DATA_DIR}/'. Run task2_data_cleaning.py first."
        )
    latest = matches[-1]
    print(f"Loading: {latest}\n")
    df = pd.read_csv(latest, parse_dates=["collected_at"])

    # Derived columns used by multiple charts
    df["engagement_index"] = (df["score"] + df["num_comments"]) / 2.0
    df["engagement_ratio"] = np.where(
        df["score"] > 0, df["num_comments"] / df["score"], np.nan
    )
    return df


# ─────────────────────────────────────────────
# CHART 1 — Story Count per Category (Bar)
# ─────────────────────────────────────────────

def chart_story_count(df, pdf):
    """Horizontal bar chart of story count per category."""
    apply_style()
    counts = df["category"].value_counts().sort_values()
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in counts.index]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(counts.index, counts.values, color=colours,
                   edgecolor="none", height=0.55)

    for bar, val in zip(bars, counts.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9, color="#F7FAFC")

    ax.set_xlabel("Number of Stories")
    ax.set_title("Stories Collected per Category", pad=14, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "01_story_count")


# ─────────────────────────────────────────────
# CHART 2 — Average Score per Category (Bar)
# ─────────────────────────────────────────────

def chart_avg_score(df, pdf):
    """Grouped bar chart: mean and median score per category."""
    apply_style()
    cats = sorted(df["category"].unique())
    means   = [df[df["category"] == c]["score"].mean()   for c in cats]
    medians = [df[df["category"] == c]["score"].median() for c in cats]

    x  = np.arange(len(cats))
    w  = 0.38
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w / 2, means,   width=w, label="Mean",
                color=colours, alpha=0.9, edgecolor="none")
    b2 = ax.bar(x + w / 2, medians, width=w, label="Median",
                color=colours, alpha=0.45, edgecolor="none")

    label_bars(ax, b1, fmt="{:.0f}")
    label_bars(ax, b2, fmt="{:.0f}")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Mean vs Median Score by Category", pad=14, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "02_avg_score")


# ─────────────────────────────────────────────
# CHART 3 — Score Distribution (Histogram)
# ─────────────────────────────────────────────

def chart_score_histogram(df, pdf):
    """Overlapping histograms of score distribution per category."""
    apply_style()
    cats = sorted(df["category"].unique())
    bins = np.linspace(0, df["score"].quantile(0.97), 35)

    fig, ax = plt.subplots(figsize=(10, 5))
    for cat in cats:
        vals = df[df["category"] == cat]["score"]
        ax.hist(vals, bins=bins, alpha=0.55, label=cat,
                color=CATEGORY_COLOURS.get(cat, ACCENT), edgecolor="none")

    ax.set_xlabel("Score")
    ax.set_ylabel("Number of Stories")
    ax.set_title("Score Distribution by Category (97th pct clipped)", pad=14, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "03_score_histogram")


# ─────────────────────────────────────────────
# CHART 4 — Score Box Plots per Category
# ─────────────────────────────────────────────

def chart_boxplots(df, pdf):
    """Side-by-side box plots showing score spread per category."""
    apply_style()
    cats = sorted(df["category"].unique())
    data = [df[df["category"] == c]["score"].dropna().values for c in cats]
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(
        data, patch_artist=True, notch=False,
        medianprops=dict(color="#F7FAFC", linewidth=2),
        whiskerprops=dict(color="#718096"),
        capprops=dict(color="#718096"),
        flierprops=dict(marker="o", markersize=3, alpha=0.4,
                        markerfacecolor="#A0AEC0", markeredgewidth=0),
    )
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Score Distribution Box Plots by Category", pad=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "04_boxplots")


# ─────────────────────────────────────────────
# CHART 5 — Score vs Comments Scatter
# ─────────────────────────────────────────────

def chart_scatter(df, pdf):
    """Scatter plot of score vs num_comments, coloured by category."""
    apply_style()
    cats = sorted(df["category"].unique())

    fig, ax = plt.subplots(figsize=(10, 6))
    for cat in cats:
        sub = df[df["category"] == cat]
        ax.scatter(
            sub["score"], sub["num_comments"],
            color=CATEGORY_COLOURS.get(cat, ACCENT),
            label=cat, alpha=0.65, s=45, edgecolors="none",
        )

    # Trend line across all data
    x = df["score"].to_numpy(dtype=float)
    y = df["num_comments"].to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() > 2:
        m, b = np.polyfit(x[mask], y[mask], 1)
        x_line = np.linspace(x[mask].min(), x[mask].max(), 200)
        ax.plot(x_line, m * x_line + b, color="#F7FAFC",
                linewidth=1.2, linestyle="--", alpha=0.5, label="trend")

    ax.set_xlabel("Score")
    ax.set_ylabel("Number of Comments")
    ax.set_title("Score vs Comments (with linear trend)", pad=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "05_scatter")


# ─────────────────────────────────────────────
# CHART 6 — Engagement Index per Category (Bar)
# ─────────────────────────────────────────────

def chart_engagement(df, pdf):
    """Bar chart of mean engagement index ((score+comments)/2) per category."""
    apply_style()
    agg = (
        df.groupby("category")["engagement_index"]
        .mean()
        .sort_values(ascending=False)
    )
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in agg.index]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(agg.index, agg.values, color=colours,
                  edgecolor="none", width=0.55)
    label_bars(ax, bars, fmt="{:.1f}")

    ax.set_ylabel("Avg Engagement Index")
    ax.set_title("Mean Engagement Index by Category\n((score + comments) / 2)",
                 pad=14, fontweight="bold")
    ax.set_xticklabels(agg.index, rotation=15, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "06_engagement")


# ─────────────────────────────────────────────
# CHART 7 — Top 10 Stories by Score (Horizontal Bar)
# ─────────────────────────────────────────────

def chart_top_stories(df, pdf):
    """Horizontal bar chart of the top-10 highest-scoring stories."""
    apply_style()
    top = df.nlargest(10, "score").iloc[::-1]   # lowest at bottom
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in top["category"]]

    # Truncate long titles for the axis
    labels = [t[:60] + "…" if len(t) > 60 else t for t in top["title"]]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(labels, top["score"], color=colours,
                   edgecolor="none", height=0.6)

    for bar, val in zip(bars, top["score"]):
        ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
                f"{int(val):,}", va="center", fontsize=8, color="#F7FAFC")

    ax.set_xlabel("Score")
    ax.set_title("Top 10 Stories by Score", pad=14, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    # Category legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLOURS[c])
        for c in CATEGORY_COLOURS
    ]
    ax.legend(handles, CATEGORY_COLOURS.keys(),
              title="Category", loc="lower right", fontsize=8)

    watermark(fig)
    fig.tight_layout()
    save_fig(fig, pdf, "07_top_stories")


# ─────────────────────────────────────────────
# CHART 8 — Dashboard: 4-Panel Summary
# ─────────────────────────────────────────────

def chart_dashboard(df, pdf):
    """
    A 2×2 summary dashboard combining four mini-charts in one figure:
      TL: Story count donut   TR: Mean score bar
      BL: Score histogram     BR: Engagement index bar
    """
    apply_style()
    cats = sorted(df["category"].unique())
    colours = [CATEGORY_COLOURS.get(c, ACCENT) for c in cats]

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("TrendPulse — Summary Dashboard",
                 fontsize=16, fontweight="bold", color="#F7FAFC", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # ── Panel A: Story-count donut ──
    ax_a = fig.add_subplot(gs[0, 0])
    counts = df["category"].value_counts().reindex(cats)
    wedges, texts, autotexts = ax_a.pie(
        counts, labels=None,
        colors=colours, autopct="%1.0f%%",
        startangle=140, pctdistance=0.78,
        wedgeprops=dict(width=0.52, edgecolor=NEUTRAL_DARK, linewidth=1.5),
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("#F7FAFC")
    ax_a.set_title("Story Share by Category", fontsize=11, pad=10)
    ax_a.legend(
        wedges, cats,
        loc="lower center", bbox_to_anchor=(0.5, -0.18),
        ncol=3, fontsize=7, framealpha=0,
    )

    # ── Panel B: Mean score bar ──
    ax_b = fig.add_subplot(gs[0, 1])
    means = [df[df["category"] == c]["score"].mean() for c in cats]
    bars  = ax_b.bar(cats, means, color=colours, edgecolor="none", width=0.55)
    label_bars(ax_b, bars, fmt="{:.0f}", fontsize=7)
    ax_b.set_ylabel("Mean Score", fontsize=9)
    ax_b.set_title("Average Score per Category", fontsize=11, pad=10)
    ax_b.set_xticklabels(cats, rotation=20, ha="right", fontsize=8)
    ax_b.spines[["top", "right"]].set_visible(False)

    # ── Panel C: Score histogram (all) ──
    ax_c = fig.add_subplot(gs[1, 0])
    all_scores = df["score"].clip(upper=df["score"].quantile(0.95))
    ax_c.hist(all_scores, bins=28, color=ACCENT, alpha=0.8, edgecolor="none")
    ax_c.set_xlabel("Score (95th pct clipped)", fontsize=9)
    ax_c.set_ylabel("Count", fontsize=9)
    ax_c.set_title("Overall Score Distribution", fontsize=11, pad=10)
    ax_c.spines[["top", "right"]].set_visible(False)

    # ── Panel D: Engagement index bar ──
    ax_d = fig.add_subplot(gs[1, 1])
    eng = [df[df["category"] == c]["engagement_index"].mean() for c in cats]
    bars_d = ax_d.bar(cats, eng, color=colours, edgecolor="none", width=0.55)
    label_bars(ax_d, bars_d, fmt="{:.0f}", fontsize=7)
    ax_d.set_ylabel("Avg Engagement Index", fontsize=9)
    ax_d.set_title("Engagement Index per Category", fontsize=11, pad=10)
    ax_d.set_xticklabels(cats, rotation=20, ha="right", fontsize=8)
    ax_d.spines[["top", "right"]].set_visible(False)

    watermark(fig)
    save_fig(fig, pdf, "08_dashboard")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("=== TrendPulse — Task 4: Charts ===\n")

    os.makedirs(CHARTS_DIR, exist_ok=True)

    df = load_data()

    date_str = datetime.now().strftime("%Y%m%d")
    pdf_path = os.path.join(CHARTS_DIR, f"trendpulse_charts_{date_str}.pdf")

    print(f"Writing charts to: {CHARTS_DIR}/\n")

    with PdfPages(pdf_path) as pdf:

        # Add PDF metadata
        meta = pdf.infodict()
        meta["Title"]   = "TrendPulse Charts"
        meta["Author"]  = "TrendPulse"
        meta["Subject"] = "HackerNews Trending Story Analysis"
        meta["CreationDate"] = datetime.now()

        chart_story_count(df, pdf)
        chart_avg_score(df, pdf)
        chart_score_histogram(df, pdf)
        chart_boxplots(df, pdf)
        chart_scatter(df, pdf)
        chart_engagement(df, pdf)
        chart_top_stories(df, pdf)
        chart_dashboard(df, pdf)

    print(f"\nAll 8 charts saved.")
    print(f"Multi-page PDF : {pdf_path}")
    print(f"Individual PNGs: {CHARTS_DIR}/")


if __name__ == "__main__":
    main()