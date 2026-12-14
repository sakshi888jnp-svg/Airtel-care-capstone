import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def _tickets():
    return pd.read_csv("data/clean/tickets.csv")


def _features():
    return pd.read_csv("outputs/subscriber_features.csv")


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(_tickets())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_city_bar_axis_starts_at_zero_and_has_no_legend():
    fig = chart_city_bar(_tickets())
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_hist_title_has_a_digit():
    fig = chart_resolution_hist(_tickets())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)


def test_hist_has_more_than_five_bars():
    fig = chart_resolution_hist(_tickets())
    ax = fig.axes[0]
    assert len(ax.patches) > 5
    plt.close(fig)


def test_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(_features())
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)
