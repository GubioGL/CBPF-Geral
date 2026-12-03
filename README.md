# Hybrid quantum physics-informed neural networks with a fixed quantum layer for forward and inverse problems

<p align="center">
  <img src="plots/hqpinn_network.gif" alt="Hybrid network: a classical network feeds qubits (Bloch spheres), a second classical network reads them out, and the loss is minimised by gradient descent" width="59%">
  <img src="plots/hqpinn_burgers.svg" alt="The viscous Burgers solution learned by the HQPINN; the points are the HQPINN trained with ibm_berlin (T = 0.1) and ibm_aachen (T = 1) in the loop" width="39%">
</p>

## Abstract

We study a physics-informed neural network whose middle block is a fixed quantum circuit with no trainable parameters
(HQPINN), on the forward and inverse problems of the viscous Burgers equation, u_t + u u_x = ν u_xx with ν = 0.01. In the
forward problem, with one common protocol and noiseless simulation, the hybrid model reaches the error of a classical
network of the same form with about half of the optimizer steps and fewer parameters at the short horizon, and a lower
error at the long horizon. Trained with a 120-qubit superconducting processor (`ibm_berlin`) in the loop, with one job
per epoch and no error mitigation, it reaches a relative error of 5.7 % in 110 epochs at the short horizon. In the
inverse problem, where the viscosity is learned together with the solution, both models identify ν at the short
horizon on a noisy emulator of the device, and with a long budget and the noiseless layer both identify it at both
horizons. Since the noiseless layer is classically computable, the simulations measure the merit of an architecture,
not a quantum advantage.

## Reference

G. G. de Lima *et al.*, *Hybrid quantum physics-informed neural networks with a fixed quantum layer for forward and
inverse problems*, in preparation (2026).

## Repository structure

```text
CBPF-Geral/
├── src/
│   ├── main/                      PINN models (models.py), physics, initial condition and FDM reference (functions.py)
│   ├── quantum_hardware/          QPU machinery: qubit chains, calibration, regression of the measured response
│   ├── Inverser_quantum_exact_pinn_paralelo.py   inverse HQPINN, noiseless circuit
│   └── Inverser_quantum_hardware_pinn.py         inverse HQPINN on a QPU or a fake backend
├── run/                           entry points: forward and inverse training, QPU and emulator runs,
│                                  compile_results.py (raw outputs -> data/), estimate_qpu_inverse.py, env.sh
├── data/                          compiled results, one set of CSVs per problem, model and T (see data/README.md)
│   ├── forward/classico/          classical PINN: width and N_col sweeps (T = 0.1, 1), control of the T = 1 QPU run
│   ├── forward/quantico/          HQPINN: noiseless sweeps, QPU runs (ibm_berlin T = 0.1, ibm_aachen T = 1), emulations
│   ├── inverse/classico/          classical PINN, inverse problem (200 and 20 000 epochs)
│   ├── inverse/quantico/          HQPINN, inverse problem (FakeAachen 200 epochs, ideal circuit 20 000, ibm_aachen T = 0.1)
│   └── inverse/referencia_200/    best 200-epoch run at T = 1 and every setting for the real-QPU run
├── plots/                         one script per figure of the paper, plus the animation above
├── requirements.txt               dependencies (requirements-lock.txt: exact versions)
└── README.md
```

## Reproducing the figures

Each script in `plots/` reads `data/` directly and writes its PDF and PNG next to itself; no other step is needed.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python plots/fig2_sim_width.py
```

| Script | Figure | Content |
|---|---|---|
| `plots/fig2_sim_width.py` | Fig. 2 | forward, noiseless: error and optimizer steps vs width n, T = 0.1 and 1 |
| `plots/fig3_sim_points.py` | Fig. 3 (Supplemental) | forward, noiseless: error and steps vs collocation points |
| `plots/fig4_qpu.py` | Fig. 4 | forward, real QPU: u(x,T) and training loss, ibm_berlin (T = 0.1) and ibm_aachen (T = 1) |
| `plots/fig7_inv_qpu.py` | Fig. 7 | inverse: learned ν, loss terms and u(x,T); FakeAachen and ibm_aachen |
| `plots/figC1_inv_long_twin.py` | Fig. 8 (Appendix C) | inverse, 20 000 epochs: error of ν and of u vs width n |
| `plots/figS_chip_aachen.py` | Supplemental | the 10-qubit chains of the inverse run on ibm_aachen |
| `plots/anim_network.py` | README | left half of the animation: renders `plots/hqpinn_network.html` to a GIF (needs google-chrome and ffmpeg) |
| `plots/anim_hqpinn.py` | README | right half of the animation: u(x,t) and the QPU points, animated SVG |

New training runs reach `data/` through `run/compile_results.py`. The scripts that use `qiskit_aer` need
`source run/env.sh` first (it preloads the `libgomp` of qiskit_aer and torch).
