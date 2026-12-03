"""HQPINN trained with the real QPU in the loop vs classical PINN and FDM reference (no emulator curves).

    .venv/bin/python plots/fig4_qpu.py      ->  plots/fig4_qpu.pdf / .png

  (a) u(x, T=0.1): classical PINN, FDM, HQPINN on ibm_berlin
  (b) training loss per epoch, T=0.1: classical PINN (width 10, seed 0) and HQPINN on ibm_berlin
  (c) u(x, T=1): classical PINN, FDM, HQPINN on ibm_aachen (mean of 8 replicas)
  (d) training loss per epoch, T=1: classical PINN and HQPINN on ibm_aachen (AdamW, then L-BFGS)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
F = HERE.parent / "data" / "forward"
ADAMW_EPOCHS = 100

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


def label(ax, text, x):
    ax.text(x, 1.04, f"({text})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def profile(ax, x, u_fdm, u_classical, u_qpu, T):
    ax.plot(x, u_fdm, color=INK, lw=1.2, label="FDM reference", zorder=3)
    # drawn over the FDM line: at T = 1 the classical PINN lies on it and would be hidden
    ax.plot(x, u_classical, color=C_CLASSICAL, lw=1.1, label="Classical PINN", zorder=4)
    ax.plot(x[2::5], u_qpu[2::5], ls="none", marker="o", ms=3.2, color=C_QPU, mec=SURFACE, mew=0.4,
            label="HQPINN on the QPU", zorder=5)
    ax.set(xlim=(0, 1), xlabel=r"$x$", ylabel=rf"$u(x,T={T:g})$")
    ax.text(0.03, 0.05, rf"$T={T:g}$", transform=ax.transAxes, fontsize=7.5, color=INK2)
    ax.legend(loc="upper right", fontsize=6.2)


def loss_axes(ax):
    ax.set(yscale="log", xlabel="epoch", ylabel=r"loss $\mathcal{L}$")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), constrained_layout=True)
    (a, b), (c, d) = axes

    # ---- T = 0.1, ibm_berlin
    p = pd.read_csv(F / "quantico/qpu_ibm_berlin_T_0.1_perfil.csv")
    profile(a, p.x, p.u_fdm, p.u_classical_seed0, p.u_qpu, 0.1)
    lc = np.load(F / "quantico/qpu_ibm_berlin_T_0.1_derivados/learning_curves.npz")
    w, s = list(lc["classical_widths"]).index(10), list(lc["classical_seeds"]).index(0)  # same n and seed as the QPU run
    ep = np.arange(1, lc["real_loss_qpu"].size + 1)
    b.plot(ep, lc["classical_loss"][w, s], color=C_CLASSICAL, lw=1.1, label="Classical PINN")
    b.plot(ep, lc["real_loss_qpu"], color=C_QPU, lw=1.1, label="HQPINN on ibm_berlin")
    loss_axes(b)
    b.set_xlim(0, ep[-1] + 2)
    b.legend(loc="upper right")

    # ---- T = 1, ibm_aachen
    q = pd.read_csv(F / "quantico/qpu_ibm_aachen_T_1_perfil.csv")
    k = pd.read_csv(F / "classico/qpu_ibm_aachen_T_1_classico_perfil.csv")
    assert np.allclose(q.x, k.x) and np.allclose(q.u_fdm, k.u_fdm)
    profile(c, q.x, q.u_fdm, k.u_classical, q.u_qpu, 1)
    hq = pd.read_csv(F / "quantico/qpu_ibm_aachen_T_1_historico.csv")
    hc = pd.read_csv(F / "classico/qpu_ibm_aachen_T_1_classico_historico.csv")
    d.axvspan(0, ADAMW_EPOCHS, color="#f0efec", lw=0, zorder=0)
    d.text(ADAMW_EPOCHS / 2, 0.96, "AdamW", transform=d.get_xaxis_transform(), ha="center", va="top", color=INK2)
    d.text((ADAMW_EPOCHS + hq.epoch.max()) / 2, 0.96, "L-BFGS", transform=d.get_xaxis_transform(), ha="center",
           va="top", color=INK2)
    d.plot(hc.epoch, hc.optimizer_loss, color=C_CLASSICAL, lw=1.1, label="Classical PINN")
    d.plot(hq.epoch, hq.optimizer_loss, color=C_QPU, lw=1.1, label="HQPINN on ibm_aachen")
    loss_axes(d)
    d.set_xlim(0, hq.epoch.max() + 5)
    d.legend(loc="lower left")

    for ax, t, x in ((a, "a", -0.19), (b, "b", -0.15), (c, "c", -0.19), (d, "d", -0.15)):
        label(ax, t, x)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig4_qpu.{ext}")
    print("saved", HERE / "fig4_qpu.pdf/.png")


if __name__ == "__main__":
    main()
