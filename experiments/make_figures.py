"""Figures and summary tables from results/*.jsonl.

Every figure has a table twin in results/tables/ (the same numbers, as CSV), and
results/summary.md collects the tables in Markdown. Colours follow the method,
never its rank, and are the same in every figure; the palettes were checked for
colour-vision safety (adjacent CVD Delta E >= 11.8). Lines carry direct labels at
their right end in addition to the legend, so identity never rests on colour alone.

Run:  python experiments/make_figures.py   (works on partial results too)
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from owadrepro import runlog  # noqa: E402
from owadrepro.compat import PROJECT_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "figures"
TAB_DIR = PROJECT_ROOT / "results" / "tables"

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
NEUTRAL = "#8a8a8a"  # No-Update reference line (not a categorical series)

METHOD = {  # name -> (label, colour); fixed across all figures
    "owad_official": ("OWAD (as released)", "#257de0"),
    "retrain_uncertainty": ("Retrain, uncertainty sampling", "#f47230"),
    "retrain_random": ("Retrain, random sampling", "#00b894"),
    "owad_select_retrain": ("OWAD selection + retrain", "#f2a600"),
    "owad_noreg": ("OWAD, regulariser off", "#ee7fac"),
    "owad_anchorfix": ("OWAD, anchor fixed", "#008a17"),
    "owad_eq8": ("OWAD, anchor fixed + Eq. 8", "#6a4ce2"),
    "retrain_notebook": ("Retrain (notebook)", "#00b894"),
    "no_update": ("No update", NEUTRAL),
    "finetune_old_only": ("Fine-tune on 2007 only", "#4d4d4d"),
}
REFERENCES = ["no_update", "finetune_old_only"]  # budget-independent: horizontal, directly labelled
MAIN = ["owad_official", "retrain_uncertainty", "retrain_random", "owad_select_retrain"]
ABLATION = ["owad_official", "owad_noreg", "owad_anchorfix", "owad_eq8"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def md(df: pd.DataFrame, fmt: str = ".3f") -> str:
    """DataFrame -> Markdown table (no extra dependency)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, fmt)
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def by_budget(df: pd.DataFrame) -> pd.DataFrame:
    """budget_pct index -> a "budget %" column printed as 1, 5, 10 (md() would format it like the values)."""
    out = df.reset_index().rename(columns={"budget_pct": "budget %"})
    out["budget %"] = out["budget %"].map(lambda v: f"{v:g}")
    return out


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print("figure", name)


def table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / f"{name}.csv", index=False)
    return df


def line(ax, x, mean, std, method, label_end=True):
    label, colour = METHOD[method]
    ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.10, linewidth=0)
    ax.plot(x, mean, color=colour, linewidth=2, solid_capstyle="round", label=label,
            marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
    if label_end:
        ax.annotate(label, (x[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)


def footnote(fig, text: str) -> None:
    # Wrapped here rather than with wrap=True: with savefig.bbox "tight", matplotlib re-wraps the text against the
    # cropped figure at save time, and a line can then run past the image's edge.
    width = int(fig.get_figwidth() * 72 / (8 * 0.52))  # characters per line at 8 pt, with some room to spare
    fig.text(0.0, -0.02, textwrap.fill(text, width), fontsize=8, color=INK2, ha="left", va="top")


def at_most(x: float, step: float = 1e-4) -> str:
    """x rounded *up* to a multiple of step, so that "at most ..." stays true (0.000541 -> "0.0006")."""
    return f"{np.ceil(x / step - 1e-9) * step:.4f}"


# --------------------------------------------------------------------------- E1
E1_ORDER = ["no_update", "owad_official", "retrain_notebook"]
E1_SETS = [  # (column, name used in tables and titles)
    ("y2011_auc", "whole 2011 file (the notebook's evaluation)"),
    ("hold2011_auc", "2011 rows neither method used"),
    ("hold2007_auc", "2007 rows neither method used"),
]


def e1_paired(df: pd.DataFrame, col: str) -> dict:
    """Retrain minus OWAD, seed by seed: how often, how much, and does it depend on the seed's detector?"""
    from scipy import stats

    piv = df.pivot(index="seed", columns="method", values=col).reindex(columns=E1_ORDER).dropna()  # complete seeds only
    diff = piv["retrain_notebook"] - piv["owad_official"]
    n = len(diff)
    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    rho, p_rho = stats.spearmanr(piv["no_update"], diff) if n > 2 else (np.nan, np.nan)
    return {
        "seeds": n,
        "retrain better": int((diff > 0).sum()),
        "OWAD better": int((diff < 0).sum()),
        "mean (retrain - OWAD)": diff.mean(),
        "95% CI low": diff.mean() - half,
        "95% CI high": diff.mean() + half,
        "Wilcoxon p": stats.wilcoxon(diff).pvalue if n > 5 else np.nan,
        "Spearman rho (No-update AUC, difference)": rho,
        "Spearman p": p_rho,
        "OWAD above No update": int((piv["owad_official"] > piv["no_update"]).sum()),
        "retrain above No update": int((piv["retrain_notebook"] > piv["no_update"]).sum()),
    }


def e1_complete(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    complete = df.groupby("seed")["method"].nunique() == len(E1_ORDER)  # a seed still running is left out
    return df[df.seed.isin(complete[complete].index)]


def fig_e1(rows: list[dict], tag: str = "e1", fig_name: str = "fig1_e1_notebook_protocol", budget: int = 20_000,
           title: str = "E1. Retraining vs OWAD, the notebook's protocol") -> str:
    """E1 (budget 20,000, the notebook's code) or E1b (10,000, the budget of its saved retraining output)."""
    df = e1_complete(rows)
    sets = [(c, name) for c, name in E1_SETS if c in df and df[c].notna().all()]

    means = []
    for col, name in sets:
        g = df.groupby("method")[col].agg(["mean", "std"]).reindex(E1_ORDER)
        for m in E1_ORDER:
            means.append({"evaluated on": name, "method": METHOD[m][0], "mean AUC": g.loc[m, "mean"],
                          "sd": g.loc[m, "std"]})
    means = table(pd.DataFrame(means), f"{tag}_notebook_protocol")
    paired = table(pd.DataFrame([{"evaluated on": name, **e1_paired(df, col)} for col, name in sets]),
                   f"{tag}_retrain_vs_owad")
    wide = df.pivot(index="seed", columns="method", values=[c for c, _ in sets])
    wide.columns = [f"{c}:{m}" for c, m in wide.columns]
    order_seeds = [42] + sorted(s for s in wide.index if s != 42)
    wide = wide.reindex(order_seeds)
    table(wide.reset_index(), f"{tag}_per_seed_auc")

    # One panel, the notebook's own evaluation: x = the seed's unadapted detector, y = after the method. The held-out
    # evaluation gives the same picture (checked below and stated in the footnote), so it is not drawn twice.
    col = "y2011_auc"
    piv = df.pivot(index="seed", columns="method", values=col).reindex(columns=E1_ORDER)
    lo, hi = piv.min().min() - 0.01, piv.max().max() + 0.01
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.plot([lo, hi], [lo, hi], color=NEUTRAL, linewidth=1.5, zorder=1)
    xm = lo + 0.25 * (hi - lo)
    ax.annotate("No update (y = x)", (xm, xm), xytext=(5, -5), textcoords="offset points", rotation=45,
                rotation_mode="anchor", ha="center", va="top", fontsize=8.5, color=INK2)
    for m, marker in (("owad_official", "o"), ("retrain_notebook", "s")):
        ax.scatter(piv["no_update"], piv[m], s=48, marker=marker, color=METHOD[m][1], edgecolor=SURFACE,
                   linewidth=1.5, zorder=3, label=METHOD[m][0])
        right = piv["no_update"].idxmax()
        ax.annotate(METHOD[m][0], (piv.loc[right, "no_update"], piv.loc[right, m]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    if 42 in piv.index:
        for m in ("owad_official", "retrain_notebook"):
            ax.annotate("42", (piv.loc[42, "no_update"], piv.loc[42, m]), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
    st = e1_paired(df, col)
    diff = piv["retrain_notebook"] - piv["owad_official"]
    below = piv["no_update"] < piv["no_update"].median()
    ax.set_title(f"Retraining better in {st['retrain better']} of {st['seeds']} seeds: {int((diff[below] > 0).sum())} of the "
                 f"{int(below.sum())} with a weaker starting detector,\n{int((diff[~below] > 0).sum())} of the "
                 f"{int((~below).sum())} with a stronger one (scored on the whole 2011 file, as the notebook does)",
                 fontsize=9.5)
    ax.set_xlabel("ROC AUC of the seed's unadapted 2007 detector (No update)")
    ax.set_ylabel("ROC AUC after the method")
    ax.set_xlim(lo, hi + 0.035)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")
    fig.suptitle(f"{title}, {df.seed.nunique()} seeds", x=0.0, ha="left", fontweight="semibold")
    held = df.pivot(index="seed", columns="method", values="hold2011_auc")
    dh = (held["retrain_notebook"] - held["owad_official"]).reindex(diff.index)
    same = int((np.sign(dh) == np.sign(diff)).sum())
    sd = piv.std()  # spread over seeds of each method's AUC
    if sd["retrain_notebook"] < 0.5 * sd["owad_official"]:
        spread = (f"Retraining trains a fresh detector on {50_000 + budget:,} rows, so it lands near the same AUC "
                  f"whatever the seed (sd {sd['retrain_notebook']:.3f}); OWAD fine-tunes the seed's own detector and "
                  f"stays close to where it started (sd {sd['owad_official']:.3f}).")
    else:
        spread = (f"Retraining trains a fresh detector on {50_000 + budget:,} rows, yet its AUC still varies with the "
                  f"seed: sd {sd['retrain_notebook']:.3f} (OWAD {sd['owad_official']:.3f}, No update "
                  f"{sd['no_update']:.3f}).")
    footnote(fig, f"One dot per seed and method; '42' marks the notebook's default seed. OWAD gets {budget:,} labels, "
                  f"retraining {budget:,} new 2011 rows. Above the grey line = better than the same seed's unadapted "
                  f"detector. {spread} "
                  f"Scored instead on the 2011 rows neither method used, the same method wins in {same} of {len(diff)} "
                  f"seeds, and the largest change in any seed's difference is {np.abs(dh - diff).max():.4f}.")
    fig.tight_layout()
    save(fig, fig_name)

    per_seed_md = []
    for col, name in sets[:2]:
        t = df.pivot(index="seed", columns="method", values=col).reindex(order_seeds)[E1_ORDER]
        t["retrain - OWAD"] = t["retrain_notebook"] - t["owad_official"]
        t.columns = [METHOD[m][0] if m in METHOD else m for m in t.columns]
        per_seed_md.append(f"\nPer seed, {name}:\n\n" + md(t.reset_index(), ".3f"))
    paired_md = paired.copy()
    for c in ("Wilcoxon p", "Spearman p"):
        paired_md[c] = paired_md[c].map(lambda v: f"{v:.2g}")
    return ("Mean ROC AUC (sd over seeds):\n\n" + md(means, ".3f")
            + "\nRetrain minus OWAD, paired by seed:\n\n" + md(paired_md, "+.4f") + "".join(per_seed_md))


def e1_budget_table(rows20: list[dict], rows10: list[dict]) -> str:
    """E1 against E1b on the seeds both have: what doubling the budget (10,000 -> 20,000) changes, per method."""
    a, b = e1_complete(rows20), e1_complete(rows10)
    seeds = sorted(set(a.seed) & set(b.seed))
    if not seeds:
        return ""
    out = []
    for col, name in E1_SETS[:2]:
        pa = a.pivot(index="seed", columns="method", values=col).loc[seeds]
        pb = b.pivot(index="seed", columns="method", values=col).loc[seeds]
        for m in E1_ORDER:
            d = pa[m] - pb[m]
            out.append({"evaluated on": name, "method": METHOD[m][0], "mean at 10,000": pb[m].mean(),
                        "mean at 20,000": pa[m].mean(), "mean change": d.mean(),
                        "seeds higher at 20,000": int((d > 0).sum()), "seeds lower": int((d < 0).sum()),
                        "seeds": len(seeds)})
    t = table(pd.DataFrame(out), "e1_budget_10k_vs_20k")
    same_start = bool((a.set_index(["seed", "method"]).loc[[(s, "no_update") for s in seeds], "y2011_auc"].values
                       == b.set_index(["seed", "method"]).loc[[(s, "no_update") for s in seeds], "y2011_auc"].values).all())
    shown = t.copy()
    for c in ("mean at 10,000", "mean at 20,000"):
        shown[c] = shown[c].map(lambda v: f"{v:.3f}")
    shown["mean change"] = shown["mean change"].map(lambda v: f"{v:+.4f}")
    return ("\nThe same seeds at both budgets (change = 20,000 minus 10,000, seed by seed). Each seed's starting "
            "detector is the same in E1 and E1b: " + ("yes, identical No-update AUCs" if same_start else "NO, check")
            + ".\n\n" + md(shown))


# --------------------------------------------------------------------------- E4
def fig_e4(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    order = [m for m in ["no_update", "owad_official", "retrain_notebook"] if m in set(df.method)]
    cols = [("tre_all_f1", "Treatment, all rows (notebook)"),
            ("tre_hold_f1", "Treatment, held-out half only"),
            ("con_hold_f1", "Control, rows not used for training")]
    flat = pd.DataFrame({"method": [METHOD[m][0] for m in order]})
    for col, _ in cols:
        g = df.groupby("method")[col]
        flat[f"{col}_mean"] = g.mean().reindex(order).values
        flat[f"{col}_std"] = g.std().reindex(order).values
    flat["seeds"] = df.groupby("method").size().reindex(order).values
    table(flat, "e4_bgl_notebook")
    fig, axes = plt.subplots(1, len(cols), figsize=(12, 3.6), sharey=True)
    for ax, (col, title) in zip(axes, cols):
        for i, m in enumerate(order):
            vals = df.loc[df.method == m, col].values
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0]
            ax.scatter(i + np.asarray(jitter), vals, s=40, color=METHOD[m][1], edgecolor=SURFACE,
                       linewidth=1.5, zorder=3)
            ax.hlines(vals.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
            ax.annotate(f"{vals.mean():.2f}", (i + 0.27, vals.mean()), va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(order)), [METHOD[m][0].replace(" (", "\n(") for m in order], fontsize=8.5)
        ax.set_xlim(-0.6, len(order) - 0.2)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("F1-score")
    n = int(flat["seeds"].max())
    fig.suptitle(f"E4. The upstream BGL notebook (DeepLog), {n} seeds", x=0.0, ha="left", fontweight="semibold")
    seeds = ", ".join(str(s) for s in df.loc[df.method == order[0], "seed"])
    footnote(fig, f"Within each group, dots left to right are seeds {seeds} (42 = the notebook's default). The "
                  "treatment file's first half is where OWAD adapts and holds 11 of its 980 anomalies; the held-out "
                  "half was never used for adaptation and holds 969.")
    fig.tight_layout()
    save(fig, "fig7_e4_bgl_notebook")
    return md(flat, ".3f")


# --------------------------------------------------------------------------- E2
def e2_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["budget_pct"] = (df["budget"] * 100).round(0)
    return df


def agg_metric(df: pd.DataFrame, methods: list[str], col: str) -> pd.DataFrame:
    sub = df[df.method.isin(methods)]
    g = sub.groupby(["method", "budget_pct"])[col].agg(["mean", "std", "count"]).reset_index()
    return g


def paired_delta(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Each run minus the No-update model of the same seed: the seed's luck cancels out."""
    base = df[df.method == "no_update"].set_index("seed")[col]
    out = df[df.method != "no_update"].copy()
    out["delta"] = out[col] - out["seed"].map(base)
    return out


def fig_budget(df: pd.DataFrame, methods: list[str], col: str, name: str, title: str, footer: str = "",
               hide: tuple[str, ...] = ()) -> str:
    """Paired-change chart. ``hide``: methods kept in the tables but not drawn (off the scale)."""
    dd = paired_delta(df, col)
    g = dd[dd.method.isin(methods)].groupby(["method", "budget_pct"])["delta"].agg(["mean", "std", "count"])
    g = g.reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axhline(0.0, color=NEUTRAL, linewidth=1.5, zorder=1, label=f"{METHOD['no_update'][0]} (zero line)")
    ref = dd[dd.method == "finetune_old_only"]["delta"]
    if len(ref):
        ax.axhline(ref.mean(), color=METHOD["finetune_old_only"][1], linewidth=1.5, zorder=1,
                   label=f"{METHOD['finetune_old_only'][0]} (no new data)")
    ends = {}
    for m in [m for m in methods if m not in hide]:
        s = g[g.method == m].sort_values("budget_pct")
        if not s.empty:
            ends[m] = s["mean"].values[-1]
            line(ax, s.budget_pct.values, s["mean"].values, s["std"].fillna(0).values, m, label_end=False)
    lo, hi = ax.get_ylim()
    vals = sorted(ends.values())
    # direct end labels only when the lines end well apart; otherwise the legend alone names them
    if all(b - a > 0.06 * (hi - lo) for a, b in zip(vals, vals[1:])):
        for m, v in ends.items():
            ax.annotate(METHOD[m][0], (g.budget_pct.max(), v), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    xt = sorted(df.loc[df.budget > 0, "budget_pct"].unique())
    ax.set_xticks(xt, [f"{v:g}%" for v in xt])
    ax.minorticks_off()
    ax.set_xlabel("Label budget (% of the 50,000-row treatment set)")
    ax.set_ylabel("Change in ROC AUC vs No update\n(same seed)")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    n = int(g["count"].max()) if len(g) else 0
    footnote(fig, f"Mean of {n} seeds of (method - No update with the same seed); band = 1 standard deviation of "
                  f"that paired difference. Every method spends the same label budget. {footer}")
    save(fig, name)

    absolute = df[df.method.isin(methods)].groupby(["budget_pct", "method"])[col].mean().unstack("method")
    absolute = absolute.reindex(columns=methods)
    absolute.columns = [METHOD[m][0] for m in absolute.columns]
    table(absolute.reset_index(), name.split("_", 1)[1] + "_absolute")
    delta = g.pivot(index="budget_pct", columns="method", values="mean").reindex(columns=methods)
    delta.columns = [METHOD[m][0] for m in delta.columns]
    table(delta.reset_index(), name.split("_", 1)[1] + "_paired_delta")
    base = df[df.method == "no_update"][col]
    head = f"No update: {base.mean():.3f} (seeds {', '.join(f'{v:.3f}' for v in base.values)})"
    if len(ref):
        head += f"; fine-tune on 2007 only: change {ref.mean():+.4f} (sd {ref.std():.4f})"
    return (head + "\n\nMean ROC AUC:\n\n" + md(by_budget(absolute), ".3f")
            + "\nMean paired change vs No update:\n\n" + md(by_budget(delta), "+.4f"))


def fig_labels(df: pd.DataFrame) -> str:
    methods = ["owad_official", "retrain_uncertainty", "retrain_random"]
    sub = df[df.method.isin(methods)].copy()
    sub["wasted"] = sub["n_anomalies_filtered"] / sub["n_labelled"].clip(lower=1)
    g = sub.groupby(["method", "budget_pct"])["wasted"].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for m in methods:
        s = g[g.method == m].sort_values("budget_pct")
        if not s.empty:
            line(ax, s.budget_pct.values, 100 * s["mean"].values, 100 * s["std"].fillna(0).values, m)
    ax.set_xscale("log")
    xt = sorted(sub["budget_pct"].unique())
    ax.set_xticks(xt, [f"{v:g}%" for v in xt])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("Label budget (% of the treatment set)")
    ax.set_ylabel("Labels spent on anomalies (%)")
    ax.set_title("E2. Where the labelling effort goes")
    ax.legend(loc="upper left", bbox_to_anchor=(1.32, 1.0))
    footnote(fig, "Share of the labelled rows that turned out to be anomalies (discarded, not used to adapt). "
                  "The treatment set is ~25% anomalies.")
    save(fig, "fig5_e2_label_use")
    wide = g.pivot(index="budget_pct", columns="method", values="mean").reindex(columns=methods) * 100
    wide.columns = [METHOD[m][0] for m in wide.columns]
    table(wide.reset_index(), "e2_label_use_pct")
    return md(by_budget(wide), ".1f")


BUDGET_RAMP = {1.0: "#84b9f3", 10.0: "#257de0", 30.0: "#0f4a96"}  # ordinal, validated (--ordinal)


def fig_e2b(e2: pd.DataFrame, rows: list[dict]) -> str:
    """Paired change vs No update for the paper-faithful adapter, by lambda_3, one line per budget."""
    pb = e2b_frame(rows)
    pb = pb[pb.omega == "eq8"]  # the importance comparison has its own figure (fig_e2b_importance)
    seeds = set(pb[pb.lam > 0].seed)  # compare on the seeds E2b has covered
    e2 = e2[e2.seed.isin(seeds)]
    official = e2[e2.method == "owad_official"][["seed", "budget_pct", "test2011_auc", "hold2007_auc"]]
    noreg = e2[e2.method == "owad_noreg"][["seed", "budget_pct", "test2011_auc", "hold2007_auc"]]
    base = e2[e2.method == "no_update"].set_index("seed")
    cols = [("test2011_auc", "2011 test half"), ("hold2007_auc", "2007 rows not used for training")]
    labels = ["as released\n(penalty inert)", "10", "100", "1000"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    out_rows = []
    for ax, (col, title) in zip(axes, cols):
        ax.axhline(0.0, color=NEUTRAL, linewidth=1.5, zorder=1)
        for b, colour in BUDGET_RAMP.items():
            ys, ss = [], []
            off = official[official.budget_pct == b]
            d_off = off[col].values - off["seed"].map(base[col]).values
            ys.append(d_off.mean()); ss.append(d_off.std(ddof=1) if len(d_off) > 1 else 0)
            for lam in (10.0, 100.0, 1000.0):
                s = pb[(pb.budget_pct == b) & (pb.lam == lam)]
                d = s[col].values - s["seed"].map(base[col]).values
                ys.append(d.mean() if len(d) else np.nan)
                ss.append(d.std(ddof=1) if len(d) > 1 else 0)
            x = np.arange(len(labels))
            ax.fill_between(x, np.array(ys) - ss, np.array(ys) + ss, color=colour, alpha=0.10, linewidth=0)
            ax.plot(x, ys, color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"{b:g}% labels")
            out_rows += [{"target": title, "budget %": b, "lambda_3": lab, "mean change": y, "sd": s_}
                         for lab, y, s_ in zip(labels, ys, ss)]
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlabel("λ3, the penalty weight")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Change in ROC AUC vs No update\n(same seed)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("E2b. OWAD's adaptation with a working anchor (paper's Eq. 7 and 8)", x=0.0, ha="left",
                 fontweight="semibold")
    footnote(fig, "Mean over seeds of (method - No update, same seed); band = 1 standard deviation. Larger λ3 holds "
                  "the model closer to the 2007 detector, as a working anchor should.")
    fig.tight_layout()
    save(fig, "fig4c_e2b_paper_adapter")
    tab = pd.DataFrame(out_rows)
    table(tab, "e2b_paper_adapter")
    tab["budget %"] = tab["budget %"].map(lambda v: f"{v:g}")
    tab["sd"] = tab["sd"].map(lambda v: f"{v:.4f}")
    tab["seeds"] = len(seeds)

    # loop check: lam = 0 (ours) against upstream's noreg, same seed and budget
    chk = pb[pb.lam == 0.0].merge(noreg, on=["seed", "budget_pct"], suffixes=("_ours", "_upstream"))
    chk["abs_diff_2011"] = (chk.test2011_auc_ours - chk.test2011_auc_upstream).abs()
    note = (f"\nLoop check (λ3 = 0, ours vs upstream 'regulariser off', {len(chk)} seeds at 10%): largest AUC "
            f"difference on 2011 = {chk.abs_diff_2011.max():.2e}\n" if len(chk) else "")
    return md(tab, "+.4f") + note


def e2b_frame(rows: list[dict]) -> pd.DataFrame:
    pb = pd.DataFrame(rows)
    pb["budget_pct"] = (pb["budget"] * 100).round(0)
    if "omega" not in pb:
        pb["omega"] = "eq8"
    pb["omega"] = pb["omega"].fillna("eq8")  # rows written before the field existed used Eq. 8
    return pb


OMEGA_STYLE = {  # importance estimate -> (label, colour, marker); pair validated (violet = Eq. 8 as in fig4)
    "eq8": ("Eq. 8 (the paper)", "#6a4ce2", "o"),
    "released": ("Released estimate", "#6aabf1", "s"),
}


def on_path(path: list[tuple[float, float]], x: float, y: float) -> float | None:
    """Vertical distance from (x, y) to a piecewise-linear path; None if x is outside the path's x-range."""
    best = None
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        if min(x0, x1) <= x <= max(x0, x1):
            yp = y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            best = abs(y - yp) if best is None else min(best, abs(y - yp))
    return best


def fig_e2b_importance(e2: pd.DataFrame, rows: list[dict]) -> str:
    """Difference B tested with a working anchor: the released importance estimate vs Eq. 8, same everything else.

    Plotted as a path: change on 2011 (x) against change on 2007 (y) as lambda_3 grows. lambda_3 = 0 is upstream's
    'regulariser off' (our loop reproduces it exactly, see fig4c). If the released estimate's points fall on Eq. 8's
    path, the estimate changes only how strong a given lambda_3 is, not what the penalty trades off.
    """
    pb = e2b_frame(rows)
    base = e2[e2.method == "no_update"].set_index("seed")
    pb = pb.assign(d11=pb.test2011_auc - pb.seed.map(base.test2011_auc),
                   d07=pb.hold2007_auc - pb.seed.map(base.hold2007_auc))
    keys = ["seed", "budget_pct", "lam"]
    eq8 = pb[(pb.omega == "eq8") & (pb.lam > 0)].set_index(keys)
    rel = pb[pb.omega == "released"].set_index(keys)
    common = eq8.index.intersection(rel.index)
    if not len(common):
        return ""
    same_rows = bool((eq8.loc[common, ["n_new_normal", "n_control_kept"]].values
                      == rel.loc[common, ["n_new_normal", "n_control_kept"]].values).all())
    nr = e2[e2.method == "owad_noreg"]
    zero = nr.assign(d11=nr.test2011_auc - nr.seed.map(base.test2011_auc),
                     d07=nr.hold2007_auc - nr.seed.map(base.hold2007_auc)).set_index(["seed", "budget_pct"])
    lams = sorted({k[2] for k in common})
    seeds = sorted({k[0] for k in common})
    budgets = sorted({k[1] for k in common})

    out, check = [], []
    for b in budgets:
        for lam in lams:
            idx = [(s, b, lam) for s in seeds if (s, b, lam) in common]
            ce, cr = eq8.loc[idx], rel.loc[idx]
            out.append({"budget %": f"{b:g}", "lambda_3": f"{lam:g}", "seeds": len(idx),
                        "2011: Eq. 8": ce.d11.mean(), "2011: released": cr.d11.mean(),
                        "2011: released - Eq. 8": (cr.d11.values - ce.d11.values).mean(),
                        "2007: Eq. 8": ce.d07.mean(), "2007: released": cr.d07.mean(),
                        "2007: released - Eq. 8": (cr.d07.values - ce.d07.values).mean()})
        dev, beyond = [], 0
        for s in seeds:
            path = [(zero.loc[(s, b), "d11"], zero.loc[(s, b), "d07"])]
            path += [(eq8.loc[(s, b, lam), "d11"], eq8.loc[(s, b, lam), "d07"]) for lam in lams]
            for lam in lams:
                d = on_path(path, rel.loc[(s, b, lam), "d11"], rel.loc[(s, b, lam), "d07"])
                if d is None:
                    beyond += 1
                else:
                    dev.append(d)
        check.append({"budget %": f"{b:g}", "released points": len(seeds) * len(lams),
                      "within the range of Eq. 8's path": len(dev), "beyond its strongest point": beyond,
                      "largest distance from the path (AUC, on 2007)": max(dev) if dev else np.nan,
                      "mean distance": float(np.mean(dev)) if dev else np.nan})

    # The figure: means over seeds at the middle budget.
    b = 10.0 if 10.0 in budgets else budgets[len(budgets) // 2]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    z = zero.loc[[(s, b) for s in seeds]]
    start = (z.d11.mean(), z.d07.mean())
    ax.scatter([0], [0], marker="X", s=70, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.annotate("No update", (0, 0), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
                color=INK2)
    ax.scatter(*start, marker="D", s=56, color=INK2, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.annotate("λ3 = 0: as released\n(the penalty does nothing)", xy=start, xytext=(start[0], start[1] * 0.55),
                ha="right", va="top", fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1, shrinkA=2, shrinkB=6, relpos=(1.0, 1.0)))
    for om, frame, dy in (("eq8", eq8, 8), ("released", rel, -14)):
        label, colour, marker = OMEGA_STYLE[om]
        pts = [start] + [(frame.loc[[(s, b, lam) for s in seeds]].d11.mean(),
                          frame.loc[[(s, b, lam) for s in seeds]].d07.mean()) for lam in lams]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colour, linewidth=2, zorder=2)
        ax.scatter(xs[1:], ys[1:], marker=marker, s=64, color=colour, edgecolor=SURFACE, linewidth=1.5, zorder=5,
                   label=label)
        for lam, x_, y_ in zip(lams, xs[1:], ys[1:]):
            ax.annotate(f"{lam:g}", (x_, y_), xytext=(0, dy), textcoords="offset points", ha="center",
                        fontsize=8, color=INK2)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(10, -3 if om == "eq8" else 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("Change in ROC AUC on the 2011 test half (vs No update, same seed)")
    ax.set_ylabel("Change in ROC AUC on 2007 rows\nnot used for training (vs No update)")
    ax.legend(title="Importance Ω", title_fontsize=9, loc="upper left")
    ax.set_xlim(left=min(0.0, ax.get_xlim()[0]))
    ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]) - 0.0008)
    ax.set_title(f"E2b. The importance estimate, with a working anchor ({b:g}% labels, mean of {len(seeds)} seeds)",
                 fontsize=10.5)
    c = next(r for r in check if r["budget %"] == f"{b:g}")
    n_in, n_all = c["within the range of Eq. 8's path"], c["released points"]
    far = c["largest distance from the path (AUC, on 2007)"]
    footnote(fig, "Each point: the adapted model at one λ3 (numbers next to the points). As λ3 grows, both paths "
                  "move back towards No update. Seed by seed, the released estimate's points lie on Eq. 8's path: "
                  f"{n_in} of {n_all} fall within its range, at most {at_most(far)} AUC from it; the rest lie beyond its "
                  "λ3 = 1000 end. The estimate changes how far along the path a given λ3 goes (on average further), "
                  "not the path itself.")
    fig.tight_layout()
    save(fig, "fig4d_e2b_importance")
    tab = table(pd.DataFrame(out), "e2b_importance")
    chk = table(pd.DataFrame(check), "e2b_importance_path_check")
    note = ("\nSame kept rows for both estimates in every pair: " + ("yes" if same_rows else "NO, check") + "\n"
            + "\nDoes the released estimate lie on Eq. 8's path (λ3 = 0, 10, 100, 1000), seed by seed?\n\n"
            + md(chk, ".4f"))
    return md(tab, "+.4f") + note


def penalty_strength_table() -> str:
    p = runlog.path("check_penalty_strength.json")
    if not p.exists():
        return ""
    import json

    d = json.loads(p.read_text())
    t = pd.DataFrame(d["cases"])[["case", "penalty_grad_norm", "ratio_to_data_term", "cos_with_p_minus_old",
                                  "cos_with_p"]]
    t.columns = ["penalty", "gradient norm", "÷ data-term gradient", "cos with (p - old)", "cos with p"]
    head = (f"Seed {d['seed']}, {d['budget'] * 100:g}% budget, after the released adaptation; data term's gradient "
            f"norm {d['data_term_grad_norm']:.3e}; the weights moved {d['relative_weight_change']:.2e} of their norm.\n\n")
    out = head + md(t, ".3g")
    imp = d.get("importance")
    if imp:
        table(pd.DataFrame(imp["tensors"]), "importance_by_tensor")
        ti = pd.DataFrame(imp["tensors"])
        ti.columns = ["parameter tensor", "size", "mask upstream multiplies it by", "share of Ω, Eq. 8",
                      "share of Ω, released"]
        out += (f"\nThe two importance estimates for the same selection ({imp['n_parameters']:,} parameters), each "
                f"scaled to a maximum of 1 as in E2b: Spearman rank correlation {imp['spearman_all_parameters']:+.2f}; "
                f"overlap of their top 1% {imp['top1pct_overlap']:.2f}; mean of the scaled Ω: Eq. 8 "
                f"{imp['mean_of_scaled_omega']['eq8']:.2e}, released {imp['mean_of_scaled_omega']['released']:.2e}. "
                f"For the move the released adaptation made, the released estimate's penalty is "
                f"{imp['released_over_eq8_penalty']:.2f} times Eq. 8's at the same λ3.\n\n" + md(ti, ".3f"))
    return out


def e3b_table(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    for col in ("p_upstream", "p_shared_edges"):
        df["ok_" + col] = [(p < 0.05) if c.startswith("shift") else (p >= 0.05) for c, p in zip(df.case, df[col])]
    t = df.groupby(["method", "case"])[["ok_p_upstream", "ok_p_shared_edges"]].mean().mul(100).reset_index()
    t.columns = ["output", "case", "correct %, upstream bins", "correct %, shared bin edges"]
    table(t, "e3b_fixed_bins")
    tot = df.groupby("method")[["ok_p_upstream", "ok_p_shared_edges"]].mean().mul(100).reset_index()
    tot.columns = ["output", "correct %, upstream bins", "correct %, shared bin edges"]
    return md(t, ".0f") + "\nAll cases:\n\n" + md(tot, ".1f")


# --------------------------------------------------------------------------- E3
def fig_e3(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    cases = [("shift", "Shift: 2011 (mixed)"), ("shift_benign", "Shift: 2011 benign only"),
             ("noshift_2007", "No shift: 2007 held-out"), ("noshift_paper", "No shift: 2011 vs its subsample")]
    sizes = sorted(df.n_t.unique())
    series = [("Isotonic", "Calibrated (OWAD)", "#257de0"), ("Uncalibrate", "Uncalibrated RMSE", "#f47230")]
    fig, axes = plt.subplots(len(sizes), len(cases), figsize=(12, 2.6 * len(sizes)), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for r, n_t in enumerate(sizes):
        for c, (case, title) in enumerate(cases):
            ax = axes[r, c]
            ax.axhline(0.05, color=NEUTRAL, linewidth=1.2, zorder=1)
            for method, label, colour in series:
                s = df[(df.case == case) & (df.method == method) & (df.n_t == n_t)]
                if s.empty:
                    continue
                med = s.groupby("k")["p_value"].median().sort_index()
                ax.scatter(s.k, s.p_value, s=10, color=colour, alpha=0.35, linewidth=0, zorder=2)
                ax.plot(med.index, med.values, color=colour, linewidth=2, marker="o", markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3)
            ax.set_yscale("log")
            ax.set_ylim(5e-4, 1.5)
            ax.set_xticks([3, 5, 10, 20, 30])
            if r == 0:
                ax.set_title(title, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"p-value\n$N_t$ = {n_t:,}")
            if r == len(sizes) - 1:
                ax.set_xlabel("Histogram bins K")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("E3. Shift detection: permutation-test p-values (gray line: 0.05)", x=0.0, ha="left",
                 fontweight="semibold")
    footnote(fig, "Below the line = 'shift'. Correct: below on the two shift columns, above on the two no-shift "
                  "columns. Dots: 3 random draws; line: median. 1,000 permutations, so p >= 0.001; where only "
                  "orange shows at 0.001, blue lies underneath it.")
    fig.tight_layout()
    save(fig, "fig6_e3_shift_detection")

    df["correct"] = np.where(df.case.str.startswith("shift"), df.p_value < 0.05, df.p_value >= 0.05)
    acc = df.groupby(["case", "method", "n_t"])["correct"].mean().unstack("method").reset_index()
    table(acc, "e3_share_correct")
    med = df.groupby(["case", "method", "n_t", "k"])["p_value"].median().reset_index()
    table(med, "e3_median_p")
    return md(acc, ".2f")


def fig_scores() -> None:
    p = runlog.path("e3_scores.npz")
    if not p.exists():
        return
    z = np.load(p)
    y = z["y_val11"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    panels = [
        (axes[0], z["s_train"], z["s_val11"][y == 0], "Raw anomaly score (RMSE)", "Before calibration"),
        (axes[1], z["c_train"], z["c_val11"][y == 0], "Calibrated output (share of 2007 scoring higher)",
         "After OWAD calibration"),
    ]
    for ax, a, b, xlabel, title in panels:
        hi = np.quantile(np.concatenate([a, b]), 0.995)
        bins = np.linspace(min(a.min(), b.min()), hi, 50)
        for vals, label, colour in ((a, "2007, training (control)", "#257de0"),
                                    (b, "2011, benign only (treatment)", "#f47230")):
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", color=colour, alpha=0.12)
            ax.hist(vals, bins=bins, density=True, histtype="step", color=colour, linewidth=2, label=label)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_yticks([])
        ax.grid(False)
    axes[0].axvline(float(z["thres"]), color=NEUTRAL, linewidth=1.2)
    axes[0].annotate("threshold", (float(z["thres"]), axes[0].get_ylim()[1] * 0.9), xytext=(4, 0),
                     textcoords="offset points", fontsize=8.5, color=INK2)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Normality shift on Kyoto: the same detector, 2007 vs 2011 normal traffic", x=0.0, ha="left",
                 fontweight="semibold")
    footnote(fig, "Density histograms, seed 42. Only benign rows are shown for 2011: what moved is normal "
                  "traffic itself, not the attacks.")
    fig.tight_layout()
    save(fig, "fig0_normality_shift")
    table(pd.DataFrame({
        "set": ["2007 training", "2011 benign"],
        "median_rmse": [np.median(z["s_train"]), np.median(z["s_val11"][y == 0])],
        "share_above_threshold": [(z["s_train"] > z["thres"]).mean(), (z["s_val11"][y == 0] > z["thres"]).mean()],
    }), "fig0_normality_shift")


def main() -> None:
    parts = ["# Results summary\n",
             "Generated by `experiments/make_figures.py` from `results/*.jsonl`. Sections follow the scope set by "
             "the staff contact: (1) does retraining's advantage over OWAD hold across seeds (E1, E1b, E2); (2) the two "
             "differences between the paper and the code in OWAD's adaptation step, and whether they affect the "
             "result (E2 variants, E2b, the two checks); (3) BGL, optional (E4); then checks beyond the scope "
             "(E3, E3b).\n"]
    fig_scores()

    parts.append("\n# 1. Does retraining's advantage hold across seeds?\n")
    e1 = runlog.read("e1_notebook_protocol.jsonl")
    if e1:
        n1 = e1_complete(e1).seed.nunique()
        parts += [f"\n## E1. Retraining vs OWAD over {n1} seeds, the notebook's protocol (ROC AUC)\n", fig_e1(e1)]
    e1b = runlog.read("e1b_notebook_10k.jsonl")
    if e1b:
        n1b = e1_complete(e1b).seed.nunique()
        parts += [f"\n## E1b. The same at the notebook's original budget, 10,000 ({n1b} seeds, ROC AUC)\n",
                  fig_e1(e1b, "e1b", "fig1b_e1b_notebook_10k", 10_000,
                         "E1b. Retraining vs OWAD at the notebook's original budget, 10,000")]
        if e1:
            parts.append(e1_budget_table(e1, e1b))
    e2 = runlog.read("e2_label_budget.jsonl")
    df = e2_frame(e2) if e2 else None
    if e2:
        parts += ["\n## E2. Paper-style protocol: ROC AUC on the 2011 test half, by label budget\n",
                  fig_budget(df, MAIN, "test2011_auc", "fig2_e2_auc_2011",
                             "E2. Adapting to 2011: held-out 2011 test half")]
        parts += ["\n## E2. ROC AUC on held-out 2007 (forgetting)\n",
                  fig_budget(df, MAIN, "hold2007_auc", "fig3_e2_auc_2007",
                             "E2. Remembering 2007: 2007 rows not used for training",
                             "Not drawn, off this scale: OWAD selection + retrain, between -0.37 and -0.29.",
                             hide=("owad_select_retrain",))]
        parts += ["\n## E2. Share of labels spent on anomalies (%)\n", fig_labels(df)]

    parts.append("\n# 2. The two differences in the adaptation step, and their effect\n")
    if e2:
        def spread(col: str) -> str:  # largest gap between the four variants' mean lines, at any budget
            m = df[df.method.isin(ABLATION)].groupby(["budget_pct", "method"])[col].mean().unstack("method")
            return at_most(float((m.max(axis=1) - m.min(axis=1)).max()))

        parts += ["\n## E2. OWAD adaptation variants, ROC AUC on 2011 test\n",
                  fig_budget(df, ABLATION, "test2011_auc", "fig4_e2_ablation_2011",
                             "E2. OWAD's adaptation variants (2011 test half)",
                             "The four lines lie on top of each other: at every budget they differ by at most "
                             f"{spread('test2011_auc')}.")]
        parts += ["\n## E2. OWAD adaptation variants, ROC AUC on held-out 2007\n",
                  fig_budget(df, ABLATION, "hold2007_auc", "fig4b_e2_ablation_2007",
                             "E2. OWAD's adaptation variants (held-out 2007)",
                             "The four lines lie on top of each other: at every budget they differ by at most "
                             f"{spread('hold2007_auc')}.")]
    ps = penalty_strength_table()
    if ps:
        parts += ["\n## The released penalty on the real model (checks/check_penalty_strength.py)\n", ps]
    e2b = runlog.read("e2b_paper_adapter.jsonl")
    if e2 and e2b:
        parts += ["\n## E2b. Working anchor (paper's Eq. 7 and 8): mean paired change vs No update\n",
                  fig_e2b(df, e2b)]
        imp = fig_e2b_importance(df, e2b)
        if imp:
            parts += ["\n## E2b. Importance estimate: released code vs Eq. 8, with the working anchor\n", imp]

    parts.append("\n# 3. BGL (optional)\n")
    e4 = runlog.read("e4_bgl_notebook.jsonl")
    if e4:
        parts += ["\n## E4. BGL notebook (DeepLog), F1-score\n", fig_e4(e4)]

    parts.append("\n# 4. Beyond the scope: the shift test\n")
    if e2 and "p_value" in df:
        pv = df.dropna(subset=["p_value"]).groupby("seed")["p_value"].first()
        parts += [f"\nOWAD shift test p-value per seed in E2 (2007 control vs 2011 treatment): "
                  f"{', '.join(f'{v:.4f}' for v in pv.values)}\n"]
    e3 = runlog.read("e3_shift_detection.jsonl")
    if e3:
        parts += ["\n## E3. Shift detection: share of correct verdicts (alpha = 0.05), all K and repeats\n",
                  fig_e3(e3)]
    e3b = runlog.read("e3b_fixed_bins.jsonl")
    if e3b:
        parts += ["\n## E3b. Same draws, upstream bins vs shared bin edges (% correct verdicts)\n", e3b_table(e3b)]
    (PROJECT_ROOT / "results" / "summary.md").write_text("\n".join(parts) + "\n")
    print("summary written")


if __name__ == "__main__":
    main()
