# Referência para o QPU real: melhor run do problema inverso em 200 épocas, T = 1

Melhor run de cada modelo em T = 1 entre as runs de `Inverso_200` (n = 10, seeds 0–9, ν_true = 0,01, N_col = 10 por época;
a HQPINN no emulador **FakeAachen**). Critério: menor erro relativo de ν. Arquivos restaurados do commit `1bb7284f1`
(`data/Inverso_200/`), com os nomes originais: `run_*.json` (resultado + configuração), `model_*.pt` (pesos finais),
`losshist_*.npz` (ν, loss do resíduo e dos dados por época), `validation_*.npz` (u(x, T) contra a solução exata).
A calibração (cadeias de 10 qubits do FakeAachen) está em `../quantico/calibracao_NQ10_fake_aachen_inverso200.npz`.
As 10 runs de cada caso estão compiladas em `../<modelo>/*_T_<T>_rodadas.csv` (linhas `epochs = 200`).

## Resultado

| Caso | seed | ν_init | ν aprendido | erro de ν | L2 rel. de u(x,T) | jobs | tempo |
|---|---|---|---|---|---|---|---|
| HQPINN, T = 1   | 4 | 0,9670 | 0,009726 | **2,7 %** | 0,0521 (circuito ideal: 0,0381) | 201 | 32 min |
| PINN clássica, T = 1   | 0 | 0,5488 | 0,010159 | 1,6 % | 0,0406 | – | 10 s |

Para comparar, mediana das 10 seeds: HQPINN 36,9 %, clássica 18,0 %.
**T = 1 é instável:** ν oscila ~20 % por época no fim do treino, então a seed 4 é a melhor de 10, não o comportamento
típico. A mediana de ν nas épocas 101–200 dá 1–7 % (comentário de `REAL_MITIGATION` em
`run/Inverser_quantum_hardware_pinn_E110.py`).

T = 0,1 não está aqui: já foi rodado no QPU real (`../quantico/qpu_ibm_aachen_T_0.1_*.csv`: seed 1, a melhor no
FakeAachen com 1,0 %; `ibm_aachen`, 200 épocas, dd_twirl, 11 cadeias → ν = 0,010331, **3,3 %**, L2 = 0,0124).

## Configuração do treino (gravada em `cfg` / `adjustments` de cada `run_*.json`)

HQPINN (`CONFIG` de `run/Inverser_quantum_hardware_pinn_E110.py`, "fixed_varpro"):

| | valor |
|---|---|
| AdamW da rede | lr 3,07e-2 → 1,2e-3 (cosseno), betas (0,77, 0,99), weight decay 6,4e-6, grad clip 10 |
| passos AdamW por época | 16 (todos sobre a única medição da época) |
| rampa do resíduo | 20 épocas; peso dos dados w_d = 85,8 |
| ν (varpro, em log) | fator β 0,97 → 0,128 (cosseno) |
| pontos | 10 de colocação aleatórios por época (resíduo e dados), estêncil de 5 pontos |
| épocas | 200 (1 job por época + calibração + validação = 202 jobs no QPU real) |
| ajustes de T = 1 (automáticos para T = 1, ν = 0,01) | CI suave em 10 pontos com peso 10; 10 épocas só de dados com ν congelado; lr constante, ÷1,5 após 5 épocas sem queda de 1 % |

PINN clássica (`CONFIG` de `run/Inverser_classical_pinn_E110.py`): lr 2,53e-2 → 3,2e-4, betas (0,73, 0,99),
weight decay 9,3e-4, rampa 10, w_d = 37,8, β 0,50 → 0,163, 16 passos por época; mesmos ajustes de T = 1.

## Configuração do QPU

| | emulador (estas referências) | `--real` (padrão do script) |
|---|---|---|
| backend | FakeAachen (Aer) | `ibm_aachen` |
| circuito | 10 qubits por cadeia, RY + camada brickwork de CNOT fixa, ⟨Z_i⟩ | igual |
| shots | 1024 por circuito (precisão 1/32) | igual |
| mitigação | `none` | `dd_twirl` (`REAL_MITIGATION`) |
| cadeias | greedy, 10 | `max`, todas as disjuntas (12 em ibm_aachen) |
| amostras de calibração por saída | 1024 | 512 |
| recalibração do polinômio | a cada 10 épocas | igual |
| pontos de validação | 100 | 30 (cada um em todas as cadeias) |
| Session | – | uma por run, limite 2 h |

## Como rodar no QPU real

Ambiente com qiskit e qiskit-ibm-runtime (o `.venv` tem qiskit 2.6.0 e runtime 0.51.0) e a conta IBM salva
(`QiskitRuntimeService.save_account`). Saída em `data/Inverso_real/ibm_aachen/`.

```bash
# 1. plano de jobs e estimativa de tempo de QPU (nada roda no QPU)
python run/estimate_qpu_inverse.py --dry-run --tfin 1 --seed 4

# 2. T = 1 com a melhor seed (ainda não rodado no QPU real)
python run/Inverser_quantum_hardware_pinn_E110.py --real --backend ibm_aachen --qubits 10 --seeds 4 \
    --tfin 1 --nu 0.01 --epochs 200

# em partes, se a Session expirar: --stop-at <época> e depois --resume; só refazer a validação: --validate-only
```

Para reproduzir as condições do emulador o mais de perto possível, acrescente
`--mitigation none --cal-samples 1024 --val-points 100`. O empacotamento das cadeias (`REAL_PACKING = "max"`) só muda
editando o script.
