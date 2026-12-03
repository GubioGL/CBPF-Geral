"""Fig. 3 -- simulations: growing the number of collocation points, noiseless HQPINN vs classical PINN.

    .venv/bin/python plots/fig3_sim_points.py      ->  plots/fig3_sim_points.pdf / .png

Data: data/forward/classico/simulacao_classico_T_*.csv and data/forward/quantico/simulador_quantico_T_*.csv: HQPINN rows
with study = "points" and the classical runs at the same widths (same protocol, 50 seeds per point).

Encoding: black = classical PINN, one colour per width = HQPINN, one marker per width in both models. Blue is left out on
purpose: it means "classical" in the other figures.

Rows: T = 0.1 (top) and T = 1 (bottom).
  (a,c) MSE of u(x,T), median over the seeds, vs N_col;
  (b,d) mean optimizer steps of the classical PINN divided by those of the HQPINN, vs N_col, one curve per width, told apart
        by the marker (log axis; above 1, the HQPINN needs fewer steps); a run that misses the target counts at the budget.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

# ---- style (same block in every script of plots/) ----------------------------------
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
C_CLASSICAL, C_QPU, C_EMU = "#2a78d6", "#eb6834", "#1baf7a"   # classical PINN, HQPINN (QPU / noiseless), HQPINN on an emulator
COL1, COL2 = 3.375, 7.0                                         # APS single and double column (in)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": 1.2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def panel_label(ax, label, x=-0.16, y=1.04):
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {HERE / name}.pdf/.png")
# -------------------------------------------------------------------------------------

MODEL = {"classical_mlp": "classical", "quantum_exact": "hqpinn"}
KEYS = ["Tfin", "n_collocation", "n", "seed"]
WIDTHS = {3: "#eda100", 5: "#dc5620", 7: "#ad2c6c", 10: "#6250d6", 15: "#1baf7a"}   # HQPINN colour of each width
MARKERS = {3: "o", 5: "s", 7: "D", 10: "^", 15: "v"}
MARKER_SIZE = {3: 4.6, 5: 4.1, 7: 3.8, 10: 4.6, 15: 4.6}   # same visual area across shapes
C_RATIO = "#7b4b2a"   # (b,d): one colour, none of the colours above, so the ratios are not read as HQPINN curves
XTICKS = list(range(10, 101, 10))
RATIO_TICKS = [1, 1.5, 2]
RATIO_LIMITS = (0.9, 2.4)


def run_stats(df, keys):
    """Median and quartiles of the MSE; mean and std of the steps (a run that misses the target counts at the step
    budget, so steps_mean is a lower bound); fraction of runs that reached the target."""
    g = df.groupby(keys)
    return pd.DataFrame(dict(
        params=g.trainable_parameters.first(), mse_median=g.mse.median(), mse_q25=g.mse.quantile(0.25),
        mse_q75=g.mse.quantile(0.75), steps_mean=g.stopped_at_step.mean(), steps_std=g.stopped_at_step.std(ddof=0),
        reached_fraction=g.target_reached.mean(), n_runs=g.size())).reset_index()


def check_same_setup(classical, hqpinn):
    """Both models must stop on the same monitor, with the same target for the same seed."""
    for name, df in (("classical", classical), ("hqpinn", hqpinn)):
        if set(df.stopping_monitor) != {"fixed_validation"}:
            raise ValueError(f"{name}: other stopping monitor {set(df.stopping_monitor)}")
    both = classical.merge(hqpinn, on=KEYS, suffixes=("_c", "_q"))
    if both.empty or not np.allclose(both.target_loss_c, both.target_loss_q, rtol=1e-9, atol=0):
        raise ValueError("classical and HQPINN runs do not share the stopping target")


def points_sweep():
    f = DATA / "forward"
    files = sorted(f.glob("classico/simulacao_classico_T_*.csv")) + sorted(f.glob("quantico/simulador_quantico_T_*.csv"))
    df = pd.concat(map(pd.read_csv, files), ignore_index=True).rename(columns={"n_qubits": "n"})
    df["model"] = df.model_family.map(MODEL)
    exact = df[(df.model == "hqpinn") & (df.study == "points")]
    classical = df[(df.model == "classical") & df.n.isin(exact.n.unique())].drop_duplicates(KEYS)
    check_same_setup(classical, exact)
    return run_stats(pd.concat([exact, classical], ignore_index=True), ["model", "Tfin", "n", "n_collocation"])


def ratio_axis(ax):
    """Classical / HQPINN steps on a log axis, with the line of equal cost."""
    ax.axhline(1.0, color=MUTED, lw=0.7, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(*RATIO_LIMITS)
    ax.set_yticks(RATIO_TICKS, [f"{t:g}" for t in RATIO_TICKS])
    ax.set_yticks([], minor=True)
    ax.set_ylabel("steps, classical / HQPINN")


def has_curve(df, model, n):
    """A width gets a line only if it has more N_col values than the two ends of the range."""
    return df[(df.model == model) & (df.n == n)].n_collocation.nunique() > 2


def style(df, model, n):
    """Line and marker of one curve, shared by the panels and the legend."""
    return dict(color=INK if model == "classical" else WIDTHS[n], lw=1.0 if has_curve(df, model, n) else 0,
                marker=MARKERS[n], ms=MARKER_SIZE[n], mec="white", mew=0.4)


def draw(ax, df, T, column):
    for model, zorder in (("hqpinn", 3), ("classical", 4)):
        for n in WIDTHS:
            g = df[(df.model == model) & (df.Tfin == T) & (df.n == n)].sort_values("n_collocation")
            ax.plot(g.n_collocation, g[column], zorder=zorder, **style(df, model, n))


def draw_ratio(ax, df, T):
    """One curve per width, all in C_RATIO, told apart by the marker: classical over HQPINN mean steps vs N_col."""
    for n in WIDTHS:
        c = df[(df.model == "classical") & (df.Tfin == T) & (df.n == n)].set_index("n_collocation").steps_mean
        q = df[(df.model == "hqpinn") & (df.Tfin == T) & (df.n == n)].set_index("n_collocation").steps_mean
        r = (c / q).dropna().sort_index()
        ax.plot(r.index, r.values, color=C_RATIO, lw=1.0, marker=MARKERS[n], ms=MARKER_SIZE[n] * 1.15, mec="white", mew=0.5,
                label=rf"$n={n}$")


def main():
    df = points_sweep()
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 3.9), constrained_layout=True)
    labels = iter("abcd")
    for row, T in enumerate((0.1, 1.0)):
        ax_mse, ax_steps = axes[row]
        draw(ax_mse, df, T, "mse_median")
        ax_mse.set_yscale("log")
        ax_mse.set_ylabel(r"MSE of $u(x,T)$")
        ax_steps.text(100, 0.985, "same number of steps", ha="right", va="top", fontsize=5.6, color=INK2)
        draw_ratio(ax_steps, df, T)
        ratio_axis(ax_steps)
        for ax in axes[row]:
            ax.set_xticks(XTICKS)
            ax.set_xlabel(r"collocation points $N_{\rm col}$")
            panel_label(ax, next(labels), x=-0.14)
        ax_mse.text(0.97, 0.95, rf"$T={T:g}$", transform=ax_mse.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    handles = []       # the legend fills column by column: one column per width, HQPINN above classical
    for n in WIDTHS:
        handles.append(Line2D([], [], label=rf"HQPINN $n={n}$", **style(df, "hqpinn", n)))
        handles.append(Line2D([], [], label=rf"classical $n={n}$", **style(df, "classical", n)))
    fig.legend(handles=handles, loc="outside upper center", ncol=5, columnspacing=1.4)
    axes[1][1].legend(loc="upper left", ncol=5, columnspacing=0.9, handlelength=1.4, fontsize=6,
                      title="classical / HQPINN steps", title_fontsize=6)
    save(fig, "fig3_sim_points")


if __name__ == "__main__":
    main()
