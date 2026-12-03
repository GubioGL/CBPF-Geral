"""README animation: the HQPINN (fixed quantum layer between two classical networks) and the viscous Burgers solution it
learns, with the real-QPU results at T = 0.1 (ibm_berlin) and T = 1 (ibm_aachen).

    .venv/bin/python plots/anim_hqpinn.py      ->  plots/hqpinn_burgers.gif

Data: FDM reference from src/main/functions.py (solve_burgers_fd, nu = 0.01); QPU profiles from
data/forward/quantico/qpu_ibm_berlin_T_0.1_perfil.csv and qpu_ibm_aachen_T_1_perfil.csv (column u_qpu).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE.parent / "src"))
from main.functions import solve_burgers_fd  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
C_CLASSICAL, C_QPU = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "font.size": 8, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.direction": "in", "ytick.direction": "in",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "legend.frameon": False})

QPU_CASES = {0.1: ("ibm_berlin", "qpu_ibm_berlin_T_0.1_perfil.csv"), 1.0: ("ibm_aachen", "qpu_ibm_aachen_T_1_perfil.csv")}
HOLD = 14                                   # frames held at each QPU time
QUBITS = 4                                  # drawn qubit lines (the runs use 10)


def frame_times():
    t = list(np.linspace(0, 0.1, 12)) + [0.1] * HOLD + list(np.linspace(0.1, 1.0, 34)[1:]) + [1.0] * (HOLD + 6)
    return np.array(t)


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=color, ec=INK2,
                                lw=0.8, alpha=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=INK)


def architecture(ax):
    """(x, t) -> pre-net -> fixed quantum layer (RY encoding + CNOT brickwork, <Z> readout) -> post-net -> u."""
    ax.set(xlim=(0, 10), ylim=(0, 6))
    ax.axis("off")
    box(ax, 0.1, 2.4, 1.1, 1.2, r"$(x,t)$", SURFACE)
    box(ax, 1.6, 2.0, 1.3, 2.0, "pre-net\n(trained)", "#dbe8f8")
    box(ax, 7.2, 2.0, 1.3, 2.0, "post-net\n(trained)", "#dbe8f8")
    box(ax, 8.85, 2.4, 1.05, 1.2, r"$u(x,t)$", SURFACE)
    ys = np.linspace(4.6, 1.4, QUBITS)
    for y in ys:
        ax.plot([3.3, 6.8], [y, y], color=INK2, lw=0.8, zorder=1)
        box(ax, 3.45, y - 0.25, 0.6, 0.5, r"$R_Y$", "#fde3d6")
        box(ax, 6.05, y - 0.25, 0.65, 0.5, r"$\langle Z\rangle$", "#fde3d6")
    for x, pairs in ((4.5, ((0, 1), (2, 3))), (5.3, ((1, 2),))):        # brickwork of CNOTs
        for a, b in pairs:
            ax.plot([x, x], [ys[a], ys[b]], color=INK, lw=0.9, zorder=2)
            ax.plot(x, ys[a], "o", color=INK, ms=3.5, zorder=3)
            ax.plot(x, ys[b], "o", mfc=SURFACE, mec=INK, ms=7, zorder=3)
            ax.plot([x - 0.09, x + 0.09], [ys[b], ys[b]], color=INK, lw=0.8, zorder=4)
            ax.plot([x, x], [ys[b] - 0.09, ys[b] + 0.09], color=INK, lw=0.8, zorder=4)
    ax.text(5.05, 5.35, "fixed quantum layer\n(no trainable parameters)", ha="center", va="center", fontsize=7, color=C_QPU)
    ax.text(5.05, 0.6, "10 qubits on the QPU, one job per epoch", ha="center", va="center", fontsize=6.5, color=INK2)
    for x0, x1 in ((1.2, 1.6), (2.9, 3.3), (6.8, 7.2), (8.5, 8.85)):
        ax.annotate("", xy=(x1, 3.0), xytext=(x0, 3.0), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    return ax.plot([], [], "o", color=C_QPU, ms=9, alpha=0.55, zorder=6)[0]


def main():
    x, times, U = solve_burgers_fd(L=1.0, Tfin=1.0, nu=0.01)
    qpu = {T: pd.read_csv(DATA / "forward" / "quantico" / f) for T, (_, f) in QPU_CASES.items()}
    fig, (ax_a, ax_u) = plt.subplots(1, 2, figsize=(8.0, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.subplots_adjust(left=0.01, right=0.98, bottom=0.15, top=0.9, wspace=0.22)
    pulse = architecture(ax_a)
    ax_u.set(xlim=(0, 1), ylim=(-1.15, 1.15), xlabel=r"$x$", ylabel=r"$u(x,t)$")
    ax_u.set_title(r"viscous Burgers: $u_t + u\,u_x = \nu\,u_{xx}$,  $\nu = 0.01$", fontsize=8)
    fdm, = ax_u.plot([], [], color=INK, lw=1.4, label="FDM reference")
    dots = {T: ax_u.plot([], [], "o", color=C_QPU, ms=3.5, mec=SURFACE, mew=0.4)[0] for T in QPU_CASES}
    label = ax_u.text(0.03, 0.94, "", transform=ax_u.transAxes, va="top", fontsize=8, color=INK2)
    note = ax_u.text(0.97, 0.94, "", transform=ax_u.transAxes, ha="right", va="top", fontsize=7.5, color=C_QPU)
    ax_u.plot([], [], "o", color=C_QPU, ms=3.5, label="HQPINN on the QPU")
    ax_u.legend(loc="lower left", fontsize=7)
    path = np.array([(0.65, 3.0), (2.25, 3.0), (3.75, 3.0), (5.0, 3.0), (6.35, 3.0), (7.85, 3.0), (9.35, 3.0)])
    ts = frame_times()

    def update(k):
        t = ts[k]
        i = int(np.argmin(np.abs(times - t)))
        fdm.set_data(x, U[i])
        label.set_text(rf"$t = {t:.2f}$")
        s = (k % 12) / 12 * (len(path) - 1)                      # the pulse runs through the network once per 12 frames
        j = min(int(s), len(path) - 2)
        pulse.set_data([path[j, 0] + (s - j) * (path[j + 1, 0] - path[j, 0])], [3.0])
        note.set_text("")
        for T, (backend, _) in QPU_CASES.items():
            shown = t >= T - 1e-9
            p = qpu[T]
            dots[T].set_data(p.x[2::5], p.u_qpu[2::5]) if shown else dots[T].set_data([], [])
            dots[T].set_alpha(1.0 if abs(t - T) < 1e-9 else 0.25)
            if abs(t - T) < 1e-9:
                note.set_text(f"T = {T:g}: trained on {backend}")
        return fdm, pulse, label, note, *dots.values()

    anim = FuncAnimation(fig, update, frames=len(ts), blit=False)
    out = HERE / "hqpinn_burgers.gif"
    anim.save(out, writer=PillowWriter(fps=12), dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
