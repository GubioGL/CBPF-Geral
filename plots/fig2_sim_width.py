"""Fig. 2 -- simulations: growing the number of qubits / neurons, classical PINN vs noiseless HQPINN, same setup.

    .venv/bin/python plots/fig2_sim_width.py      ->  plots/fig2_sim_width.pdf / .png

Data: data/forward/classico/simulacao_classico_T_*.csv and data/forward/quantico/simulador_quantico_T_*.csv, rows with
study = "width" (n = 2..15, N_col = 10 and 100, 50 seeds per point). Colour: model. Marker and line: N_col.

Rows: T = 0.1 (top) and T = 1 (bottom).
  (a,d) MSE of u(x,T), median over the seeds, vs width n (band: interquartile range);
  (b,e) mean optimizer steps of the classical PINN divided by those of the HQPINN, vs n (log axis; above 1, the HQPINN needs
        fewer steps). A run that misses the target counts at the budget, so both means are lower bounds of the steps needed;
  (c,f) the same MSE vs number of trainable parameters.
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
MODELS = {"classical": ("Classical PINN", C_CLASSICAL), "hqpinn": ("HQPINN (noiseless)", C_QPU)}
NCOL_STYLE = {100: dict(ls="-", lw=1.3, marker="o", ms=3.4, alpha=0.14), 10: dict(ls=(0, (3, 1.5)), lw=1.0, marker="^", ms=3.4, alpha=0.08)}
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


def width_sweep():
    f = DATA / "forward"
    files = sorted(f.glob("classico/simulacao_classico_T_*.csv")) + sorted(f.glob("quantico/simulador_quantico_T_*.csv"))
    df = pd.concat(map(pd.read_csv, files), ignore_index=True).rename(columns={"n_qubits": "n"})
    df["model"] = df.model_family.map(MODEL)
    width = df[df.study == "width"]
    check_same_setup(width[width.model == "classical"], width[width.model == "hqpinn"])
    return run_stats(width, ["model", "Tfin", "n_collocation", "n"])


def series(df, model, T, ncol):
    return df[(df.model == model) & (df.Tfin == T) & (df.n_collocation == ncol)].sort_values("n")


def line(ax, x, y, color, st):
    ax.plot(x, y, color=color, ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=st["ms"], mec=color)


def mse_panel(ax, df, T, x_col):
    for model, (_, color) in MODELS.items():
        for ncol, st in NCOL_STYLE.items():
            g = series(df, model, T, ncol)
            ax.fill_between(g[x_col], g.mse_q25, g.mse_q75, color=color, alpha=st["alpha"], lw=0)
            line(ax, g[x_col], g.mse_median, color, st)
    ax.set_yscale("log")
    ax.set_ylabel(r"MSE of $u(x,T)$")


def ratio_axis(ax):
    """Classical / HQPINN steps on a log axis, with the line of equal cost."""
    ax.axhline(1.0, color=MUTED, lw=0.7, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(*RATIO_LIMITS)
    ax.set_yticks(RATIO_TICKS, [f"{t:g}" for t in RATIO_TICKS])
    ax.set_yticks([], minor=True)
    ax.set_ylabel("steps, classical / HQPINN")


def steps_panel(ax, df, T):
    """One curve per N_col: mean steps of the classical PINN over those of the HQPINN at the same n."""
    ax.text(15.3, 0.985, "same number of steps", ha="right", va="top", fontsize=5.6, color=INK2)
    for ncol, st in NCOL_STYLE.items():
        c, q = series(df, "classical", T, ncol).set_index("n"), series(df, "hqpinn", T, ncol).set_index("n")
        line(ax, c.index, c.steps_mean / q.steps_mean, INK, st)
    ratio_axis(ax)
    ax.set_xlabel(r"width $n$ (qubits / neurons)")


def main():
    df = width_sweep()
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.9), constrained_layout=True)
    labels = iter("abcdef")
    for row, T in enumerate((0.1, 1.0)):
        ax_n, ax_steps, ax_params = axes[row]
        if not (df.Tfin == T).any():       # no runs at this T in data/forward yet: empty, labelled row
            for ax in axes[row]:
                panel_label(ax, next(labels), x=-0.25)
                ax.set_xticks([]), ax.set_yticks([])
                ax.text(0.5, 0.5, rf"$T={T:g}$: runs pending", transform=ax.transAxes, ha="center", va="center",
                        fontsize=7, color=INK2)
            continue
        mse_panel(ax_n, df, T, "n")
        ax_n.set_xlabel(r"width $n$ (qubits / neurons)")
        steps_panel(ax_steps, df, T)
        mse_panel(ax_params, df, T, "params")
        ax_params.set_xscale("log")
        ax_params.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
        ax_params.set_xticks([], minor=True)
        ax_params.set_xlabel("trainable parameters")
        for ax in (ax_n, ax_steps):
            ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
        for ax in axes[row]:
            panel_label(ax, next(labels), x=-0.25)
        ax_n.text(0.97, 0.95, rf"$T={T:g}$", transform=ax_n.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    handles = [Line2D([], [], color=c, lw=1.3, label=lbl) for lbl, c in MODELS.values()]
    handles += [Line2D([], [], color=INK2, ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=st["ms"], mec=INK2,
                       label=rf"$N_{{\rm col}}={n}$") for n, st in NCOL_STYLE.items()]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, columnspacing=1.6)
    save(fig, "fig2_sim_width")


if __name__ == "__main__":
    main()
