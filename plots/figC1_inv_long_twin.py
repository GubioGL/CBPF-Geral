"""Fig. 8 (Appendix C) -- inverse problem, error versus the size n, with the number of trainable parameters on the top axes.

    .venv/bin/python plots/figC1_inv_long_twin.py      ->  plots/figC1_inv_long_twin.pdf / .png

Data: data/inverse/classico/simulacao_classico_T_<T>_rodadas.csv and data/inverse/quantico/simulador_quantico_T_<T>_rodadas.csv,
rows with epochs = 20 000: classical PINN and HQPINN with the ideal (noiseless) circuit, n = 3, 5, 7, 10, 12, 15, seeds 0-10.

Rows: T = 0.1 (top) and T = 1 (bottom). Columns:
  (a,c) MSE of nu, the mean over the seeds of (nu - nu_true)^2 (band: 95% bootstrap interval of that mean), versus n.
        The top axis gives, at each n, the number of trainable parameters of each model, one above the other in the colour
        of the model (nu, updated in closed form, is not counted): HQPINN 21n+61, classical PINN 42n+71;
  (b,d) MSE of u(x,T), median over the seeds (band: interquartile range), versus n.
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

NU = 0.01
EPOCHS = 20000
SIZES, SEEDS = (3, 5, 7, 10, 12, 15), tuple(range(11))
SOURCES = {"classical": "classico/simulacao_classico", "hqpinn": "quantico/simulador_quantico"}
MODELS = {"classical": (C_CLASSICAL, "o", "Classical PINN"), "hqpinn": (C_QPU, "^", "HQPINN, ideal circuit")}
TOP_ROWS = ("classical", "hqpinn")   # top to bottom: the two numbers of trainable parameters stacked at each n
TOP_Y, TOP_DY = 1.035, 0.075          # axes coordinates of the lower number and the step to the upper one


def mean_ci(values, bound, n_boot=2000, level=0.95):
    """Bootstrap interval of the mean over the seeds; bound 0 = lower, 1 = upper (fixed RNG: reproducible)."""
    v = np.asarray(values)
    means = np.random.default_rng(0).choice(v, (n_boot, len(v))).mean(axis=1)
    return np.quantile(means, ((1 - level) / 2, (1 + level) / 2)[bound])


def size_errors(T):
    """Per model and size: MSE of nu with its 95% bootstrap interval, median and quartiles of the MSE of u(x,T)."""
    df = pd.concat([pd.read_csv(DATA / "inverse" / f"{src}_T_{T:g}_rodadas.csv").assign(model=m)
                    for m, src in SOURCES.items()], ignore_index=True)
    df = df[(df.epochs == EPOCHS) & df["size"].isin(SIZES) & df.seed.isin(SEEDS)].assign(se_nu=lambda d: (d.nu - NU) ** 2)
    counts = df.groupby("model").size()
    if not (counts == len(SIZES) * len(SEEDS)).all():
        raise ValueError(f"expected {len(SIZES) * len(SEEDS)} runs per model at T = {T:g}:\n{counts}")
    g = df.groupby(["model", "size"])
    return pd.DataFrame(dict(mse_nu=g.se_nu.mean(), mse_nu_ci_lo=g.se_nu.agg(mean_ci, 0), mse_nu_ci_hi=g.se_nu.agg(mean_ci, 1),
                             mse_u_median=g.mse_u.median(), mse_u_q25=g.mse_u.quantile(0.25),
                             mse_u_q75=g.mse_u.quantile(0.75), params=g.params.first())).reset_index()


def decades(values):
    return 10 ** np.floor(np.log10(np.min(values))), 10 ** np.ceil(np.log10(np.max(values)))


def draw(ax, d, x_col, y_col, band):
    for model, (color, marker, _) in MODELS.items():
        g = d[d.model == model].sort_values(x_col)
        ax.fill_between(g[x_col], g[band[0]], g[band[1]], color=color, alpha=0.15, lw=0)
        ax.plot(g[x_col], g[y_col], color=color, marker=marker, ms=4.5, mec=SURFACE, mew=0.5, lw=1.1)


def parameter_axis(ax, d, sizes):
    """Top axis (black) with ticks at the sizes n; at each tick the number of trainable parameters of each model,
    one above the other, in the colour of the model."""
    top = ax.secondary_xaxis("top")
    top.set_xticks(sizes, [""] * len(sizes))
    top.tick_params(axis="x", length=2.5, color="black")
    top.spines["top"].set_color("black")
    for row, model in enumerate(reversed(TOP_ROWS)):
        color, _, _ = MODELS[model]
        params = d[d.model == model].set_index("size")["params"]
        for n in sizes:
            ax.text(n, TOP_Y + row * TOP_DY, str(int(params[n])), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=6.5, color=color, clip_on=False)
    ax.text(0.5, TOP_Y + len(TOP_ROWS) * TOP_DY + 0.01, "trainable parameters", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=7.5, clip_on=False)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True)
    labels = iter("abcd")
    for row, T in enumerate((0.1, 1.0)):
        ax_nu, ax_u = axes[row]
        d = size_errors(T)
        sizes = sorted(d["size"].unique())
        draw(ax_nu, d, "size", "mse_nu", band=("mse_nu_ci_lo", "mse_nu_ci_hi"))
        ax_nu.set(yscale="log", ylim=decades(np.r_[d.mse_nu_ci_lo, d.mse_nu_ci_hi]), ylabel=r"MSE of $\nu$")
        draw(ax_u, d, "size", "mse_u_median", band=("mse_u_q25", "mse_u_q75"))
        ax_u.set(yscale="log", ylim=decades(np.r_[d.mse_u_q25, d.mse_u_q75]), ylabel=r"MSE of $u(x,T)$")
        for ax in (ax_nu, ax_u):
            ax.set(xticks=sizes, xlim=(sizes[0] - 1, sizes[-1] + 1), xlabel=r"width $n$ (qubits / neurons)")
            panel_label(ax, next(labels), x=-0.16, y=1.27 if ax is ax_nu else 1.04)
        parameter_axis(ax_nu, d, sizes)
        ax_u.text(0.97, 0.95, rf"$T={T:g}$", transform=ax_u.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    handles = [Line2D([], [], color=c, marker=m, ms=4.5, mec=SURFACE, lw=1.2, label=lbl) for c, m, lbl in MODELS.values()]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, columnspacing=1.8)
    save(fig, "figC1_inv_long_twin")


if __name__ == "__main__":
    main()
