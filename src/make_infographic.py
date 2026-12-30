"""Build reports/infographic.png from reports/metrics.json and the dataset.

Run after src/churn.py:   python src/make_infographic.py
Every number on the image is read from metrics.json or computed from the data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BLUE, GREY, INK, MUTED, GRID, PANEL = "#257de0", "#c4c4c4", "#191919", "#666666", "#e6e6e6", "#f5f7fa"


def churn_rate_by(df: pd.DataFrame, col: str, order=None, bins=None) -> pd.Series:
    key = pd.cut(df[col], bins, labels=order) if bins else df[col]
    rate = (df["Churn"] == "Yes").groupby(key, observed=True).mean() * 100
    return rate.reindex(order) if order is not None else rate


def panel_title(ax, text, sub=None):
    ax.text(0, 1.17, text, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK, va="bottom")
    if sub:
        ax.text(0, 1.08, sub, transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")


def style_bars(ax, labels, values, colors, fmt):
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(values) * 0.02, fmt(v),
                ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", length=0, labelsize=11, colors=INK)
    ax.set_facecolor("white")


def main() -> None:
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    df = pd.read_csv(ROOT / "data" / "telco_customer_churn.csv")

    contract = churn_rate_by(df, "Contract", order=["Month-to-month", "One year", "Two year"])
    tenure = churn_rate_by(df, "tenure", order=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
                           bins=[-1, 12, 24, 48, 72])

    cm = m["confusion_matrix"]
    churners = cm["tp"] + cm["fn"]
    test_n = sum(cm.values())
    cost = m["cost_per_customer"]
    saving_vs_all = (1 - cost["model"] / cost["contact_everybody"]) * 100
    saving_vs_none = (1 - cost["model"] / cost["contact_nobody"]) * 100

    fig = plt.figure(figsize=(12, 16), facecolor="white")
    gs = fig.add_gridspec(4, 2, height_ratios=[0.95, 2.5, 2.5, 0.5],
                          hspace=0.6, wspace=0.28, left=0.07, right=0.93, top=0.885, bottom=0.03)

    # ---- header (fixed positions above the grid)
    fig.text(0.07, 0.957, "Predicting Customer Churn", fontsize=34, fontweight="bold", color=INK, va="center")
    fig.text(0.07, 0.927, f"A machine learning model for a telecom company  |  {m['rows']:,} customers, "
             f"{m['churn_rate']*100:.1f}% churned", fontsize=14, color=MUTED, va="center")
    fig.text(0.07, 0.905, "Goal: find the customers worth a retention offer, and measure the savings in dollars.",
             fontsize=12.5, color=INK, va="center")

    # ---- KPI tiles
    tiles = [
        (f"{m['test_roc_auc']:.2f}", "ROC-AUC", "on held-out customers"),
        (f"{m['recall']*100:.0f}%", "of churners caught", f"{cm['tp']} of {churners} in the test set"),
        (f"{m['precision']*100:.0f}%", "of contacts are churners", "the price of catching nearly all"),
        (f"{saving_vs_all:.0f}%", "lower cost", "than contacting every customer"),
    ]
    kpi = gs[0, :].subgridspec(1, 4, wspace=0.08)
    for i, (big, label, sub) in enumerate(tiles):
        ax = fig.add_subplot(kpi[0, i]); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color=PANEL, zorder=0))
        ax.text(0.5, 0.66, big, ha="center", va="center", fontsize=32, fontweight="bold", color=BLUE)
        ax.text(0.5, 0.35, label, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(0.5, 0.17, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

    # ---- churn by contract and by tenure
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "Contract type", "Share of customers who churned")
    style_bars(ax, ["Month-to-month", "One year", "Two year"], contract.values,
               [BLUE, GREY, GREY], lambda v: f"{v:.1f}%")

    ax = fig.add_subplot(gs[1, 1])
    panel_title(ax, "Time as a customer", "Share of customers who churned")
    style_bars(ax, list(tenure.index), tenure.values, [BLUE, GREY, GREY, GREY], lambda v: f"{v:.1f}%")

    # ---- cost per customer
    ax = fig.add_subplot(gs[2, 0])
    panel_title(ax, "Cost per customer", "Retention offers plus revenue lost to missed churners")
    style_bars(ax, ["Do nothing", "Contact\neveryone", "Use the\nmodel"],
               [cost["contact_nobody"], cost["contact_everybody"], cost["model"]],
               [GREY, GREY, BLUE], lambda v: f"\\${v:,.2f}")

    # ---- what the model did with the test set
    ax = fig.add_subplot(gs[2, 1])
    panel_title(ax, f"The {test_n:,} customers in the test set", "What the model flagged for a retention offer")
    flagged = cm["tp"] + cm["fp"]
    rows = [("Customers who churned", churners, cm["tp"], cm["fn"]),
            ("Customers who stayed", cm["tn"] + cm["fp"], cm["fp"], cm["tn"])]
    ax.set_xlim(0, test_n * 0.74); ax.set_ylim(-0.6, 1.9)
    for y, (name, total, hit, rest) in zip((1.1, 0.1), rows):
        ax.barh(y, hit, height=0.5, color=BLUE)
        ax.barh(y, rest, left=hit + test_n * 0.004, height=0.5, color=GREY)
        ax.text(0, y + 0.38, f"{name}: {total:,}", fontsize=11, fontweight="bold", color=INK, va="bottom")
        ax.text(hit / 2, y, f"{hit:,}", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        if rest > test_n * 0.12:
            ax.text(hit + test_n * 0.004 + rest / 2, y, f"{rest:,}", ha="center", va="center", fontsize=11,
                    color=INK, fontweight="bold")
        else:
            ax.text(hit + rest + test_n * 0.012, y, f"{rest:,} missed", ha="left", va="center",
                    fontsize=11, color=INK, fontweight="bold")
    ax.text(0, -0.55, "Blue = flagged for an offer.  Grey = not flagged.", fontsize=10, color=MUTED, va="center")
    ax.axis("off")

    # ---- footer
    ax = fig.add_subplot(gs[3, :]); ax.axis("off")
    a = m["assumptions"]
    ax.text(0, 0.62, f"Cost assumptions: a missed churner costs \\${a['cost_missed_churner']}, "
            f"a retention offer costs \\${a['cost_retention_offer']}. Different costs change the result.",
            fontsize=10, color=MUTED, va="center")
    ax.text(0, 0.22, f"Model: {m['best_model']}, 5-fold cross-validation, 80/20 split. Data: IBM Telco Customer "
            "Churn sample dataset.   github.com/wadera3399/telco-churn-prediction", fontsize=10, color=MUTED, va="center")

    out = ROOT / "reports" / "infographic.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(f"Saved {out}  ({saving_vs_all:.1f}% vs everyone, {saving_vs_none:.1f}% vs nobody)")


if __name__ == "__main__":
    main()
