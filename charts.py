"""Part C chart contract: each function returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars that start at zero."""
    t = _closed(tickets)
    means = t[t["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values, color="#4c78a8")
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.3, "%.1f" % v, ha="center")
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s resolves slowest at %.1f h, %s fastest at %.1f h" %
                 (means.idxmax(), means.max(), means.idxmin(), means.min()))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (closed tickets)."""
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(x, bins=30, color="#59a14f", edgecolor="white")
    ax.axvline(x.median(), color="black", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Tickets")
    ax.set_title("Median ticket takes %.1f h, mean %.1f h: a long right tail" % (x.median(), x.mean()))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    num = features.select_dtypes("number")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax)
    with_churn = corr["churned"].drop("churned")
    top = with_churn.abs().idxmax()
    ax.set_title("Churn is most linked to %s (r = %.2f)" % (top, with_churn[top]))
    return fig
