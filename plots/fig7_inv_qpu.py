"""Inverse problem, real QPU: learned nu and u(x,T), one case per final time.

    .venv/bin/python plots/fig7_inv_qpu.py      ->  plots/fig7_inv_qpu.pdf / .png

Data (data/inverse/):
  classico/simulacao_classico_T_<T>_historico.csv, quantico/simulador_quantico_T_<T>_{historico,perfis}.csv, rows with
  epochs = 200: classical PINN and HQPINN on FakeAachen, 10 runs each (seeds 0-9, n = 10);
  quantico/qpu_ibm_aachen_T_<T>_{resumo,historico,perfil}.csv: the real-QPU run. T = 0.1 was run on ibm_aachen (seed 1,
  200 epochs); T = 1 shows the emulator baselines with a "pending" label until its files exist.

  (a,d) learned nu vs epoch: classical PINN and HQPINN on FakeAachen (median over the 10 runs); real QPU, if present;
  (b,e) the two terms of the training loss per epoch, mean absolute error of the residual (solid) and of the data
        (dashed): same medians, and the real QPU;
  (c,f) u(x,T): exact solution; real QPU, if present.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

INV = DATA / "inverse"
NU = 0.01
EPOCHS = 200                     # the emulator baseline
EMULATOR, QPU = "FakeAachen", "ibm_aachen"
SOURCES = {"classical": "classico/simulacao_classico", "hqpinn": "quantico/simulador_quantico"}


def compiled(T, model, kind):
    d = pd.read_csv(INV / f"{SOURCES[model]}_T_{T:g}_{kind}.csv")
    return d[d.epochs == EPOCHS]


def pending_note(ax, text, x, y):
    ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center", fontsize=7, color=INK2,
            bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=MUTED, lw=0.5), zorder=10)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.5), constrained_layout=True)
    labels = iter("abcdef")
    for row, T in enumerate((0.1, 1.0)):
        ax_nu, ax_loss, ax_u = axes[row]
        for model, color in (("classical", C_CLASSICAL), ("hqpinn", C_EMU)):
            g = compiled(T, model, "historico").groupby("epoch")[["nu", "loss_residual", "loss_data"]].median()
            ax_nu.plot(g.index, g.nu, color=color, lw=1.0)
            ax_loss.plot(g.index, g.loss_residual, color=color, lw=0.9)
            ax_loss.plot(g.index, g.loss_data, color=color, lw=0.9, ls=(0, (3, 1.5)))
        ax_nu.axhline(NU, color=INK, ls=(0, (3, 1.5)), lw=0.8, zorder=1)
        ax_nu.annotate(rf"$\nu_{{\rm true}}={NU:g}$", xy=(175, NU), xytext=(150, NU / 5), ha="center", va="center",
                       fontsize=7, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6))
        xlim = (1, EPOCHS)
        ax_nu.set(yscale="log", xlim=xlim, ylim=(NU / 20, 1.2), xlabel=r"epoch $k$", ylabel=r"learned $\nu_k$")
        ax_loss.set(yscale="log", xlim=xlim, xlabel=r"epoch $k$", ylabel="loss terms")
        p = compiled(T, "hqpinn", "perfis")
        p = p[(p["size"] == 10) & (p.seed == 0)]
        ax_u.plot(p.x, p.u_exact, color=INK, lw=1.2, zorder=3)
        ax_u.set(xlim=(0, 1), xlabel=r"$x$", ylabel=rf"$u(x,T={T:g})$")
        ax_u.text(0.03, 0.05, rf"$T={T:g}$", transform=ax_u.transAxes, ha="left", va="bottom", fontsize=7.5, color=INK2)
        base = INV / "quantico" / f"qpu_{QPU}_T_{T:g}"
        if Path(f"{base}_resumo.csv").exists():
            n, q = pd.read_csv(f"{base}_historico.csv"), pd.read_csv(f"{base}_perfil.csv")
            ax_nu.plot(n.epoch, n.nu, color=C_QPU, lw=1.2, zorder=5)
            ax_loss.plot(n.epoch, n.loss_residual, color=C_QPU, lw=1.1, zorder=5)
            ax_loss.plot(n.epoch, n.loss_data, color=C_QPU, lw=1.1, ls=(0, (3, 1.5)), zorder=5)
            step = 1 if len(q) <= 50 else 4      # the QPU validation has 30 points: all of them
            ax_u.plot(q.x[::step], q.u_qpu[::step], ls="none", marker="o", ms=3.0, color=C_QPU, mec=SURFACE, mew=0.3, zorder=5)
        else:
            for ax, x in ((ax_nu, 0.55), (ax_loss, 0.55), (ax_u, 0.64)):
                pending_note(ax, rf"QPU run at $T={T:g}$ pending", x, 0.80)
        for ax in axes[row]:
            panel_label(ax, next(labels), x=-0.2)
    handles = [Line2D([], [], color=C_CLASSICAL, lw=1.0, label="classical PINN (median)"),
               Line2D([], [], color=C_EMU, lw=1.0, label=f"HQPINN on {EMULATOR} (median)"),
               Line2D([], [], color=C_QPU, lw=1.2, marker="o", ms=3, mec=SURFACE, mew=0.3, label=f"HQPINN on {QPU}"),
               Line2D([], [], color=INK, lw=1.2, label=r"exact solution; $\nu_{\rm true}$ dashed"),
               Line2D([], [], color=INK2, lw=0.9, label="loss: residual"),
               Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)), label="loss: data")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, columnspacing=1.4)
    save(fig, "fig7_inv_qpu")


if __name__ == "__main__":
    main()
