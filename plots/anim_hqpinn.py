"""README animation (animated SVG, plays inside <img> on GitHub): the HQPINN, a fixed quantum layer between two classical
networks, and the viscous Burgers solution it learns, with the real-QPU results at T = 0.1 (ibm_berlin) and T = 1
(ibm_aachen).

    .venv/bin/python plots/anim_hqpinn.py      ->  plots/hqpinn_burgers.svg

Animation by CSS only (as docs/assets/hero-animado.svg of GubioGL/q-learning): the curve u(x,t) is a flipbook of frames,
each shown during its slot of the cycle; the pulse runs through the network on its own loop. With prefers-reduced-motion
the last frame (t = 1) is shown still.
Data: FDM reference from src/main/functions.py (solve_burgers_fd, nu = 0.01); QPU profiles from
data/forward/quantico/qpu_ibm_berlin_T_0.1_perfil.csv and qpu_ibm_aachen_T_1_perfil.csv (column u_qpu).
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE.parent / "src"))
from main.functions import solve_burgers_fd  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
C_NET, C_QPU, C_QPU_LIGHT = "#dbe8f8", "#eb6834", "#fde3d6"
W, H = 1200, 440
DURATION = 9.0                              # s per cycle of the curve
PULSE = 1.6                                 # s per pass of the pulse through the network
QPU_CASES = {0.1: ("ibm_berlin", "qpu_ibm_berlin_T_0.1_perfil.csv"), 1.0: ("ibm_aachen", "qpu_ibm_aachen_T_1_perfil.csv")}
HOLD = 14                                   # frames held at each QPU time
PX0, PX1, PY0, PY1 = 700, 1160, 60, 380    # plot box (svg px): x in [0, 1], u in [-1.15, 1.15]


def frame_times():
    t = list(np.linspace(0, 0.1, 12)) + [0.1] * HOLD + list(np.linspace(0.1, 1.0, 34)[1:]) + [1.0] * (HOLD + 6)
    return np.array(t)


def sx(x):
    return PX0 + np.asarray(x) * (PX1 - PX0)


def sy(u):
    return PY1 - (np.asarray(u) + 1.15) / 2.3 * (PY1 - PY0)


def path(x, u):
    return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(sx(x), sy(u)))


def visible(start, stop, n):
    """Keyframes of a slot [start, stop) of n frames: opacity 1 inside the slot, 0 outside."""
    a, b = 100 * start / n, 100 * stop / n
    before = f"0%,{a - 0.01:.3f}%{{opacity:0}}" if start else ""
    after = f"{b:.3f}%,100%{{opacity:0}}" if stop < n else "100%{opacity:1}"
    return f"{before}{a:.3f}%,{b - 0.01:.3f}%{{opacity:1}}{after}"


def architecture():
    """(x, t) -> pre-net -> fixed quantum layer (RY encoding + CNOT brickwork, <Z> readout) -> post-net -> u."""
    s = []

    def box(x, y, w, h, text, fill, size=20):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{INK2}" stroke-width="1.5"/>')
        for i, line in enumerate(text.split("\n")):
            dy = (i - (text.count("\n")) / 2) * (size + 4)
            s.append(f'<text x="{x + w / 2}" y="{y + h / 2 + dy}" class="t" font-size="{size}">{line}</text>')

    box(20, 185, 90, 70, "(<tspan font-style=\"italic\">x</tspan>, <tspan font-style=\"italic\">t</tspan>)", SURFACE)
    box(140, 150, 110, 140, "pre-net\n(trained)", C_NET, 18)
    box(510, 150, 110, 140, "post-net\n(trained)", C_NET, 18)
    ys = np.linspace(110, 330, 4)
    for y in ys:
        s.append(f'<line x1="280" y1="{y}" x2="480" y2="{y}" stroke="{INK2}" stroke-width="1.5"/>')
        box(292, y - 17, 46, 34, "R<tspan baseline-shift=\"sub\" font-size=\"12\">Y</tspan>", C_QPU_LIGHT, 17)
        box(426, y - 17, 50, 34, "⟨Z⟩", C_QPU_LIGHT, 17)
    for x, pairs in ((362, ((0, 1), (2, 3))), (400, ((1, 2),))):        # brickwork of CNOTs
        for a, b in pairs:
            s.append(f'<line x1="{x}" y1="{ys[a]}" x2="{x}" y2="{ys[b]}" stroke="{INK}" stroke-width="1.8"/>')
            s.append(f'<circle cx="{x}" cy="{ys[a]}" r="5" fill="{INK}"/>')
            s.append(f'<circle cx="{x}" cy="{ys[b]}" r="11" fill="{SURFACE}" stroke="{INK}" stroke-width="1.8"/>')
            s.append(f'<path d="M{x - 11},{ys[b]} h22 M{x},{ys[b] - 11} v22" stroke="{INK}" stroke-width="1.8"/>')
    s.append(f'<text x="380" y="52" class="t" font-size="17" fill="{C_QPU}">fixed quantum layer</text>')
    s.append(f'<text x="380" y="74" class="t" font-size="15" fill="{C_QPU}">(no trainable parameters)</text>')
    s.append(f'<text x="380" y="385" class="t" font-size="15" fill="{INK2}">10 qubits on the QPU, one job per epoch</text>')
    for x0, x1 in ((110, 140), (250, 280), (480, 510)):
        s.append(f'<path d="M{x0},220 L{x1 - 2},220" stroke="{INK2}" stroke-width="1.5" marker-end="url(#arrow)"/>')
    s.append(f'<circle cx="0" cy="220" r="11" fill="{C_QPU}" opacity="0.55" class="pulse"/>')
    return s


def plot_axes():
    s = []
    for v in np.arange(0, 1.01, 0.2):
        s.append(f'<line x1="{sx(v):.1f}" y1="{PY0}" x2="{sx(v):.1f}" y2="{PY1}" stroke="{GRID}"/>')
        s.append(f'<text x="{sx(v):.1f}" y="{PY1 + 22}" class="t" font-size="15" fill="{INK2}">{v:.1f}</text>')
    for v in (-1, -0.5, 0, 0.5, 1):
        s.append(f'<line x1="{PX0}" y1="{sy(v):.1f}" x2="{PX1}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{PX0 - 10}" y="{sy(v):.1f}" class="t" font-size="15" fill="{INK2}" style="text-anchor:end">{v:g}</text>')
    s.append(f'<path d="M{PX0},{PY0} V{PY1} H{PX1}" fill="none" stroke="{INK2}" stroke-width="1.2"/>')
    s.append(f'<text x="{(PX0 + PX1) / 2}" y="{PY1 + 50}" class="t" font-size="18" font-style="italic">x</text>')
    s.append(f'<text x="{PX0 - 58}" y="{(PY0 + PY1) / 2}" class="t" font-size="18" '
             f'transform="rotate(-90 {PX0 - 58} {(PY0 + PY1) / 2})"><tspan font-style="italic">u</tspan>(<tspan '
             f'font-style="italic">x</tspan>, <tspan font-style="italic">t</tspan>)</text>')
    s.append(f'<text x="{(PX0 + PX1) / 2}" y="{PY0 - 25}" class="t" font-size="18">viscous Burgers: '
             f'u<tspan baseline-shift="sub" font-size="12">t</tspan> + u u<tspan baseline-shift="sub" font-size="12">x</tspan>'
             f' = ν u<tspan baseline-shift="sub" font-size="12">xx</tspan>,  ν = 0.01</text>')
    lx, ly = PX0 + 20, PY1 - 50                                             # legend, lower left: always empty
    s.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 30}" y2="{ly}" stroke="{INK}" stroke-width="2.5"/>')
    s.append(f'<text x="{lx + 40}" y="{ly}" class="t" font-size="15" style="text-anchor:start">FDM reference</text>')
    s.append(f'<circle cx="{lx + 15}" cy="{ly + 24}" r="5" fill="{C_QPU}"/>')
    s.append(f'<text x="{lx + 40}" y="{ly + 24}" class="t" font-size="15" style="text-anchor:start">HQPINN on the QPU</text>')
    return s


def main():
    x, times, U = solve_burgers_fd(L=1.0, Tfin=1.0, nu=0.01)
    keep = np.r_[np.arange(0, len(x), 4), len(x) - 1]                     # 129 of 512 points: enough for a smooth curve
    ts = frame_times()
    n = len(ts)
    css, frames = [], []
    # one keyframe per slot; identical consecutive frames (the holds) share one group
    starts = [0] + [k for k in range(1, n) if ts[k] != ts[k - 1]]
    for g, (a, b) in enumerate(zip(starts, starts[1:] + [n])):
        t = ts[a]
        u = U[int(np.argmin(np.abs(times - t)))]
        css.append(f"@keyframes f{g}{{{visible(a, b, n)}}} .f{g}{{animation:f{g} {DURATION}s linear infinite}}")
        frames.append(f'<g class="fr f{g}"><path d="{path(x[keep], u[keep])}" fill="none" stroke="{INK}" stroke-width="2.6"/>'
                      f'<text x="{PX0 + 20}" y="{PY0 + 22}" class="t" font-size="17" fill="{INK2}" style="text-anchor:start">'
                      f'<tspan font-style="italic">t</tspan> = {t:.2f}</text></g>')
    qpu = []
    for i, (T, (backend, f)) in enumerate(QPU_CASES.items()):
        p = pd.read_csv(DATA / "forward" / "quantico" / f)
        first = int(np.argmax(np.isclose(ts, T)))
        last = n - 1 - int(np.argmax(np.isclose(ts[::-1], T)))
        a, b = 100 * first / n, 100 * (last + 1) / n
        css.append(f"@keyframes q{i}{{0%,{a - 0.01:.3f}%{{opacity:0}}{a:.3f}%,{b - 0.01:.3f}%{{opacity:1}}"
                   f"{b:.3f}%,100%{{opacity:.25}}}} .q{i}{{animation:q{i} {DURATION}s linear infinite}}")
        css.append(f"@keyframes n{i}{{0%,{a - 0.01:.3f}%{{opacity:0}}{a:.3f}%,{b - 0.01:.3f}%{{opacity:1}}"
                   f"{b:.3f}%,100%{{opacity:0}}}} .n{i}{{animation:n{i} {DURATION}s linear infinite}}")
        dots = "".join(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{C_QPU}" stroke="{SURFACE}" stroke-width="1"/>'
                       for cx, cy in zip(sx(p.x[2::5]), sy(p.u_qpu[2::5])))
        qpu.append(f'<g class="q{i}">{dots}</g>')
        qpu.append(f'<text x="{PX1 - 10}" y="{PY0 + 22}" class="t n{i}" font-size="16" fill="{C_QPU}" style="text-anchor:end">'
                   f'T = {T:g}: trained on {backend}</text>')
    last_frame = f"f{len(starts) - 1}"
    style = (".t{font-family:Arial,Helvetica,'DejaVu Sans',sans-serif;text-anchor:middle;"
             "dominant-baseline:central}"
             ".fr{opacity:0}"
             f"@keyframes pulse{{from{{transform:translateX(65px)}}to{{transform:translateX(565px)}}}}"
             f".pulse{{animation:pulse {PULSE}s linear infinite}}"
             + "".join(css)
             + "@media (prefers-reduced-motion:reduce){.fr,.pulse,[class^=q],[class^=n],[class*=' n']{animation:none}"
             f".{last_frame}{{opacity:1}}.n0{{opacity:0}}.q0{{opacity:.25}}}}")
    svg = "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
        'aria-label="HQPINN: a fixed quantum layer between two classical networks learns the viscous Burgers solution; '
        'the points are the HQPINN trained with ibm_berlin (T = 0.1) and ibm_aachen (T = 1) in the loop">',
        f"<style>{style}</style>",
        f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
        *architecture(), *plot_axes(), *frames, *qpu, "</svg>"])
    out = HERE / "hqpinn_burgers.svg"
    out.write_text(svg, encoding="utf-8")
    ET.fromstring(svg)                                                     # self-check: well-formed XML
    print(f"saved {out} ({out.stat().st_size / 1024:.0f} kB, {len(starts)} frames)")


if __name__ == "__main__":
    main()
