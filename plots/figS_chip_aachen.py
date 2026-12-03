"""Chip map (Supplemental Material) -- the 11 disjoint 10-qubit chains of the inverse-problem run on the 156-qubit
heavy-hex lattice of ibm_aachen (IBM Heron r2), T = 0.1.

    .venv/bin/python plots/figS_chip_aachen.py      ->  plots/figS_chip_aachen.pdf / .png

Data: data/inverse/quantico/acoplamento_ibm_aachen.csv (couplers of the device, from its fake snapshot) and
data/inverse/quantico/qpu_ibm_aachen_T_0.1_cadeias.csv (chains of the run).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)
    print(f"saved {HERE / name}.pdf/.png")
# -------------------------------------------------------------------------------------

ROW, PERIOD = 16, 20          # Heron r2: rows of 16 qubits, each followed by 4 bridge qubits (20 indices per period)
C_QPU_TINT = "#f3a582"       # lighter step of the orange hue: alternate chains


def positions(edges, n_qubits):
    """Lattice coordinates: row qubit q at (q mod 20, -2 (q div 20)); a bridge qubit below the row qubit it couples to.
    Checked: every coupler joins two neighbouring sites."""
    pos = {}
    for q in range(n_qubits):
        block, i = divmod(q, PERIOD)
        if i < ROW:
            pos[q] = (i, -2 * block)
    for a, b in edges:
        for bridge, other in ((a, b), (b, a)):
            if bridge % PERIOD >= ROW and other < bridge:
                pos[bridge] = (pos[other][0], pos[other][1] - 1)
    for a, b in edges:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        assert abs(xa - xb) + abs(ya - yb) == 1, (a, b)
    return pos


def main():
    q = DATA / "inverse" / "quantico"
    edges = pd.read_csv(q / "acoplamento_ibm_aachen.csv")[["q0", "q1"]].to_numpy()
    chains = pd.read_csv(q / "qpu_ibm_aachen_T_0.1_cadeias.csv")
    pos = positions(edges, int(edges.max()) + 1)
    rows = -min(y for _, y in pos.values()) + 1
    fig, ax = plt.subplots(figsize=(COL1 * 0.9, COL1 * 0.9 * rows / ROW), constrained_layout=True)
    for a, b in edges:
        ax.plot(*zip(pos[a], pos[b]), color=GRID, lw=0.8, zorder=1)
    used = set(chains.qubit)
    idle = np.array([xy for k, xy in pos.items() if k not in used])
    ax.scatter(idle[:, 0], idle[:, 1], s=7, color="#d4d3cf", zorder=3, lw=0)
    for k, g in chains.groupby("chain"):
        xy = np.array([pos[n] for n in g.qubit])
        color = C_QPU if k % 2 == 1 else C_QPU_TINT
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.6, zorder=2, solid_capstyle="round")
        ax.scatter(xy[:, 0], xy[:, 1], s=11, color=color, zorder=4, edgecolor=SURFACE, lw=0.5)
        mid = xy[len(xy) // 2 - 1:len(xy) // 2 + 1].mean(0)
        ax.text(*mid, str(k), fontsize=5.2, color=INK, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="circle,pad=0.12", fc=SURFACE, ec="none"))
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, ROW - 0.4)
    ax.set_ylim(-rows + 0.4, 0.6)
    ax.axis("off")
    save(fig, "figS_chip_aachen")


if __name__ == "__main__":
    main()
