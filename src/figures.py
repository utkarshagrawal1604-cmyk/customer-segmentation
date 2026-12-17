"""
Draws the three figures in figures/.

    python src/figures.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segmentation import (FEATURES, K, RANDOM_STATE, SEGMENT_NAMES,  # noqa: E402
                          choose_k, load_data)

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"

BLUE = "#257de0"        # categorical slot 1 - the only series hue used
CONTEXT = "#D4D4D4"     # unhighlighted points
INK = "#191919"
INK2 = "#666666"


def style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#BBBBBB", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "legend.frameon": False, "savefig.dpi": 400,
        "savefig.bbox": "tight", "figure.dpi": 110,
    })


def letter(ax, ch, dx=-0.20):
    ax.text(dx, 1.04, ch, transform=ax.transAxes, fontweight="bold",
            fontsize=11, va="bottom", ha="left", color=INK)


def figure_1(df):
    """Distribution of each measurement."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    spec = [("Age", "Age (years)", "Spread across all ages"),
            ("Income", "Annual income (k$)", "Income peaks in the middle"),
            ("Spending", "Spending score (1-100)", "Spending is broad")]
    for ax, (col, xlabel, title), ch in zip(axes, spec, "abc"):
        ax.hist(df[col], bins=16, color=BLUE, edgecolor="white", linewidth=0.7)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="y", color="#EEEEEE", linewidth=0.8)
        ax.set_axisbelow(True)
        letter(ax, ch, -0.22)
    axes[0].set_ylabel("Customers")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_data_overview.png")
    plt.close(fig)


def figure_2(scores):
    """How the number of clusters was chosen."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax1.plot(scores.index, scores["inertia"], "-o", color=BLUE,
             linewidth=2, markersize=5)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("The elbow sits at k = 5")
    ax1.annotate("k = 5", xy=(5, scores.loc[5, "inertia"]),
                 xytext=(6.1, scores.loc[5, "inertia"] + 55),
                 color=INK2, fontsize=9,
                 arrowprops=dict(arrowstyle="->", color=INK2, linewidth=0.9))

    ax2.plot(scores.index, scores["silhouette"], "-o", color=BLUE,
             linewidth=2, markersize=5)
    best = scores["silhouette"].idxmax()
    ax2.scatter([best], [scores.loc[best, "silhouette"]], s=130,
                facecolor="none", edgecolor=INK, linewidth=1.4, zorder=4)
    ax2.text(best + 0.42, scores.loc[best, "silhouette"],
             f"{scores.loc[best, 'silhouette']:.3f}", fontsize=9,
             color=INK, va="center")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette score")
    ax2.set_title("Silhouette agrees: k = 5 is best")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#EEEEEE", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.margins(x=0.08)
    letter(ax1, "a", -0.17)
    letter(ax2, "b", -0.17)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_choosing_k.png")
    plt.close(fig)


def figure_3(df, profile):
    """The five segments, one panel each, plus their sizes.

    Faceted rather than drawn as one five-colour scatter: five categorical
    hues cannot be told apart reliably under colour-vision deficiency, so
    each panel highlights one segment against the rest in grey.
    """
    order = list(profile.index)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    flat = axes.flatten()

    for ax, seg, ch in zip(flat[:5], order, "abcde"):
        inside = df["Segment"] == seg
        ax.scatter(df.loc[~inside, "Income"], df.loc[~inside, "Spending"],
                   s=16, color=CONTEXT, linewidth=0)
        ax.scatter(df.loc[inside, "Income"], df.loc[inside, "Spending"],
                   s=22, color=BLUE, linewidth=0)
        ax.set_title(seg, pad=14)
        # stats go above the axes, never on top of the points
        ax.text(0.0, 1.01,
                f"n = {int(profile.loc[seg, 'Customers'])}  "
                f"\u00b7  mean age {profile.loc[seg, 'MeanAge']:.0f}",
                transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        ax.set_xlim(5, 145)
        ax.set_ylim(-5, 105)
        ax.set_xticks([25, 75, 125])
        ax.set_yticks([0, 50, 100])
        letter(ax, ch, -0.24)

    for ax in (flat[0], flat[3]):
        ax.set_ylabel("Spending score")
    for ax in (flat[3], flat[4]):
        ax.set_xlabel("Income (k$)")

    ax = flat[5]
    sizes = profile["Customers"].sort_values()
    ax.barh(range(len(sizes)), sizes.values, color=BLUE,
            edgecolor="white", linewidth=0.7)
    for i, v in enumerate(sizes.values):
        ax.text(v + 1.6, i, str(int(v)), va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels(sizes.index, fontsize=8)
    ax.set_xlabel("Customers")
    ax.set_title("Segment sizes")
    ax.set_xlim(0, 95)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.8)
    ax.set_axisbelow(True)
    letter(ax, "f", -0.42)

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_segments.png")
    plt.close(fig)


if __name__ == "__main__":
    style()
    FIGDIR.mkdir(exist_ok=True)
    df = load_data()
    X = StandardScaler().fit_transform(df[FEATURES])
    scores = choose_k(X)
    km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(X)
    df["Segment"] = pd.Series(km.labels_).map(SEGMENT_NAMES).values
    profile = df.groupby("Segment").agg(
        Customers=("CustomerID", "count"),
        MeanAge=("Age", "mean"),
        MeanIncome=("Income", "mean"),
        MeanSpending=("Spending", "mean")).round(1)
    profile = profile.sort_values("MeanSpending", ascending=False)

    figure_1(df)
    figure_2(scores)
    figure_3(df, profile)
    print(f"wrote three figures into {FIGDIR}")
