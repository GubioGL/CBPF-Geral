"""Reproduce the two-panel T=1 comparison from supplied experimental CSVs.

Run with Python, numpy, pandas and matplotlib. Original values are not smoothed.
Panel (b) contains the recorded fixed-point validation objective, not solution MSE.
"""
from pathlib import Path
import hashlib
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MultipleLocator, LogLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DISPLAY_POINTS = 40  # Only the measured quantum profiles are subsampled for display.
DOWNLOADS = Path("C:/Users/Usuario/Downloads")
CLASSICAL = DOWNLOADS / "Experiment1Modified/CBPF_classical_adaptive_results_vol2/benchmarks/benchmark_29f45f1c5a24"
SOURCE_PATHS = {
    "noisy_history": DOWNLOADS / "training_history (NoiseSimulation).csv",
    "noisy_solution": DOWNLOADS / "u_x_Tfin(NoisiSimulation).csv",
    "qpu_history": DOWNLOADS / "training_history (Quantuml).csv",
    "qpu_solution": DOWNLOADS / "u_x_Tfin(Quantum).csv",
    "classical_history": CLASSICAL / "training_history(Classical).csv",
    "classical_solution": CLASSICAL / "u_x_Tfin(Classical).csv",
}


def load_inputs():
    """Keep a local, byte-for-byte copy so the figure can be regenerated."""
    data, sources = {}, {}
    (ROOT / "inputs").mkdir(parents=True, exist_ok=True)
    for key, original in SOURCE_PATHS.items():
        local = ROOT / "inputs" / f"{key}.csv"
        if not local.exists():
            shutil.copy2(original, local)
        sources[key] = {
            "original_path": str(original),
            "local_file": str(local.relative_to(ROOT)),
            "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
        }
        data[key] = pd.read_csv(local)
    return data, sources


def validate(data):
    qpu = data["qpu_solution"]
    x, ref = qpu["x"].to_numpy(), qpu["fdm_reference"].to_numpy()
    replicas = [f"qpu_replica_{i}" for i in range(8)]
    qpu_mean = qpu[replicas].mean(axis=1).to_numpy()
    assert len(x) == 200 and np.all(np.diff(x) > 0)
    assert np.isfinite(qpu[replicas].to_numpy()).all()
    np.testing.assert_allclose(qpu_mean, qpu["qpu_mean"], atol=1e-14, rtol=0)
    for kind in ("classical", "noisy"):
        sol = data[f"{kind}_solution"]
        np.testing.assert_array_equal(sol["x"], x)
        np.testing.assert_array_equal(sol["u_fdm"], ref)
    np.testing.assert_array_equal(data["classical_solution"]["t"], np.ones(len(x)))
    for kind in ("classical", "noisy", "qpu"):
        history = data[f"{kind}_history"]
        np.testing.assert_array_equal(history["epoch"], np.arange(1, 501))
        monitor = history.dropna(subset=["monitor_loss"])
        np.testing.assert_array_equal(monitor["epoch"], np.r_[1, np.arange(10, 501, 10)])
        assert np.isfinite(monitor["monitor_loss"]).all()
        assert (monitor["monitor_loss"] > 0).all()
        np.testing.assert_allclose(
            monitor["monitor_loss"], monitor["monitor_pde_mse"] + monitor["monitor_ic_mse"],
            rtol=1e-10, atol=1e-13,
        )
    return x, ref, qpu_mean


def make_figure(data, x, ref, qpu_mean):
    shown = np.rint(np.linspace(0, len(x) - 1, DISPLAY_POINTS)).astype(int)
    assert len(np.unique(shown)) == DISPLAY_POINTS
    # Match the reference's sans-serif typography, blue/orange palette and light grid.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "mathtext.fontset": "dejavusans", "axes.labelsize": 13,
        "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.edgecolor": "#666666", "axes.linewidth": 0.9,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "text.color": "#252525", "axes.labelcolor": "#252525",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    blue, orange, light_orange = "#3B7FB8", "#D76D3D", "#D99570"
    fig = plt.figure(figsize=(12.8, 4.55), facecolor="#F5F4EF")
    frame = FancyBboxPatch(
        (0.013, 0.025), 0.974, 0.95,
        boxstyle="round,pad=0.007,rounding_size=0.026",
        transform=fig.transFigure, facecolor="white", edgecolor="#DCDCD4",
        linewidth=1.4, zorder=-10,
    )
    fig.add_artist(frame)
    left = fig.add_axes([0.085, 0.185, 0.337, 0.655])
    right = fig.add_axes([0.535, 0.185, 0.405, 0.655])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="#E1E1E1", linewidth=0.7)
        ax.tick_params(direction="in", length=3, width=0.8)

    left.plot(x, data["classical_solution"]["u_classical"], color=blue,
              linewidth=1.85, label="classical PINN", zorder=4.5)
    left.plot(x, ref, color="#161616", linewidth=1.8, label="FDM reference", zorder=4)
    left.plot(x[shown], data["noisy_solution"]["u_measured"].to_numpy()[shown], color=light_orange,
              linestyle="-.", linewidth=1.2, label="HQPINN, noisy simulation", zorder=2)
    # Show 40 evenly spaced original samples, including both endpoints; no smoothing.
    left.plot(x[shown], qpu_mean[shown], linestyle="none", marker="o", markersize=4.8,
              markeredgewidth=0.45, markeredgecolor="white", color=orange,
              label="HQPINN on the QPU (8-replica mean)", zorder=5)
    left.set(xlim=(0, 1), ylim=(-0.46, 0.60), xlabel=r"$x$", ylabel=r"$u(x,T=1.0)$")
    left.xaxis.set_major_locator(MultipleLocator(0.2))
    left.yaxis.set_major_locator(MultipleLocator(0.2))
    left.text(0.025, 0.04, r"$T=1.0$", transform=left.transAxes, fontsize=12, color="#4B4B4B")
    left.legend(loc="upper right", frameon=False, fontsize=8.0, handlelength=1.7,
                handletextpad=0.65, labelspacing=0.4, borderaxespad=0.35, markerscale=1.0)

    for key, label, color, style, width in (
        ("classical", "classical PINN", blue, "-", 1.9),
        ("noisy", "HQPINN, noisy simulation", light_orange, "-.", 1.7),
        ("qpu", "HQPINN on the QPU", orange, "-", 1.9),
    ):
        monitor = data[f"{key}_history"].dropna(subset=["monitor_loss"])
        right.plot(monitor["epoch"], monitor["monitor_loss"], color=color,
                   linestyle=style, linewidth=width, label=label)
    right.set_yscale("log")
    right.set(xlim=(0, 510), ylim=(5e-4, 1.2), xlabel="epochs",
              ylabel=r"loss $\mathcal{L}$")
    right.xaxis.set_major_locator(MultipleLocator(100))
    right.yaxis.set_major_locator(LogLocator(base=10))
    right.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    right.yaxis.set_minor_formatter(NullFormatter())
    right.legend(loc="upper right", frameon=False, fontsize=9.2,
                 handlelength=2.0, labelspacing=0.5, borderaxespad=0.65)
    fig.text(0.026, 0.89, "(a)", fontsize=15, fontweight="bold")
    fig.text(0.468, 0.89, "(b)", fontsize=15, fontweight="bold")
    # Preserve a fixed-size figure rather than cropping differently for each format.
    stem = ROOT / "burgers_T1_adaptive_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(ROOT / "preview.png", dpi=150)
    plt.close(fig)


def main():
    data, sources = load_inputs()
    x, ref, mean = validate(data)
    make_figure(data, x, ref, mean)
    report = {
        "sources": sources,
        "T": 1.0,
        "profile_points": len(x),
        "displayed_quantum_profile_points": DISPLAY_POINTS,
        "displayed_quantum_profile_indices": np.rint(np.linspace(0, len(x)-1, DISPLAY_POINTS)).astype(int).tolist(),
        "qpu_replicas": 8,
        "qpu_mean_max_abs_difference_from_csv": float(np.max(np.abs(mean-data["qpu_solution"]["qpu_mean"]))),
        "profile_mse_vs_fdm": {
            "classical": float(np.mean((data["classical_solution"]["u_classical"]-ref)**2)),
            "qpu_mean": float(np.mean((mean-ref)**2)),
            "noisy_measured": float(np.mean((data["noisy_solution"]["u_measured"]-ref)**2)),
        },
        "final_validation_loss": {k: float(data[f"{k}_history"]["monitor_loss"].dropna().iloc[-1])
                                  for k in ("classical", "noisy", "qpu")},
        "panel_b_metric": "Recorded monitor_loss: fixed-point PDE MSE + IC MSE (IC weight=1).",
        "panel_b_qpu_aggregation": "Recorded measured objective across validation points assigned to physical replicas and repeated measurements; not the PDE loss of the pointwise replica-mean profile.",
        "transformations": "Arithmetic mean of the eight QPU profile replicas. For display only, both measured quantum profiles use 40 evenly spaced original samples, including endpoints. Classical and FDM curves and all numerical metrics retain all 200 samples. Panel (b) is unchanged. No smoothing, medians, uncertainty bands or fabricated initial predictions.",
        "excluded_qpu_csv_classical": "Use the separately supplied classical result instead of the different classical_pinn column embedded in the QPU CSV.",
    }
    (ROOT / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    caption = (
        "Adaptive-training comparison for the viscous Burgers equation at T = 1.0. "
        "(a) Final-time profiles from the classical PINN, the noisy quantum simulation, "
        "and the arithmetic mean of eight QPU replicas, compared with the finite-difference "
        "(FDM) reference. The noisy-simulation profile uses the measured output, not its "
        "calibrated surrogate. The two measured quantum profiles display 40 evenly spaced "
        "original samples (including endpoints), without smoothing; classical and FDM "
        "curves use all 200 supplied samples. Numerical metrics retain the full data. "
        "(b) Recorded fixed-point validation objective (PDE residual MSE plus initial-condition "
        "MSE, with unit IC weight) versus epoch (one optimizer outer step). Validation is recorded at "
        "step 1 and every 10 steps. Quantum-device and noisy-simulation validation use the "
        "measured shared-center monitor. QPU validation aggregates the sampled pointwise "
        "losses and monitor repetitions; it is not the PDE residual of the mean profile in "
        "panel (a). An optimizer outer step is not equivalent to a QPU job. These single-run "
        "histories do not provide medians or interquartile ranges across independent runs.\n"
    )
    (ROOT / "figure_caption.txt").write_text(caption, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
