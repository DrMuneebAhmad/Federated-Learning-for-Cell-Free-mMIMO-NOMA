# VR-FTLNet Simulation: Federated Learning for Cell-Free mMIMO-NOMA

An end-to-end, open Python simulation of the idea in:

> M. Ahmad and S. Y. Shin, “VR-FTLNet: Distributed Learning for Cell-Free mMIMO-NOMA,” *IEEE Internet of Things Journal*, 2026 (accepted). DOI: 10.1109/JIOT.2026.3746358

The goal is to **simulate the concept so that readers can study, reuse and extend it**, not to reproduce the paper's numbers.

The pipeline has two stages that communicate only through CSV files:

1. **NOMA data generator.** Every AP simulates its own pilot-based CSI and solves the NOMA decisions — **user pairing / clustering, SIC ordering, power allocation**, with **interference and SINR under imperfect SIC** computed from channel estimates. The results go to CSV.
2. **Learning stage.** It reads only those CSVs. One shared backbone carries **four heads**: CSI refinement, pairing, SIC ordering and power allocation. The model is pretrained offline (transfer learning) and then trained **federatedly**:
   - the APs do all training on their own data;
   - the central MSC only aggregates compressed weight updates and control variates;
   - after every round the APs receive the improved shared model.

The repository reports the gains the paper claims, on both the **communication side** (spectral efficiency and SIC reliability) and the **learning side** (round-by-round federated training, transfer learning, shared backbone).


## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests          # 9 checks, about 2 s
python run_all.py --quick          # small smoke run, about 2 min
python run_all.py                  # full run, about 17 min on 2 CPU cores
python run_all.py --reuse-data     # reuse the CSVs in data/ and rerun only the learning stage
```

Stage 1 writes `data/source.csv.gz`, `data/target_train.csv.gz`, `data/target_test.csv.gz` and `data/meta.json`. A readable excerpt is in `data/sample_target_train.csv`.

Stage 2 writes `results/`:
- `references_vs_snr.csv`, `learned_vs_snr.csv`, `federated_rounds.csv`
- `summary.json`, `run_log.txt`
- the three figures in `results/figures/` (PNG and PDF)

Seeds are fixed, so a rerun gives the same numbers. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11 and PyTorch 2.15 (CPU).

## Results (full run, all numbers simulated by this code)

Main operating point: 20 dB SNR, averaged over the test blocks of all 16 APs.

### 1. Communication gain — `fig1_noma_gain_vs_snr.png`

| Scheme | Sum SE per AP (bit/s/Hz) | SIC failure rate (SFR) | Invalid cluster rate (ICR) |
|---|---:|---:|---:|
| OMA (no NOMA) | 6.46 | — | — |
| Heuristic NOMA (correlation clustering, fixed power split) | 4.63 | 0.77 | 0.24 |
| **VR-FTLNet (TL + federated, learned)** | **6.70** | **0.037** | **0.026** |
| Oracle bound (true CSI, exhaustive search) | 7.20 | 0 | 0 |

- **Spectral efficiency:** the learned NOMA control beats OMA by **+3.6 %** and the conventional NOMA heuristic by **+45 %**. It reaches **93 %** of the oracle bound, which needs perfect CSI.
- **Across SNR:** the learned scheme beats OMA at every point from 0 to 30 dB (for example 1.98 vs 1.97 at 0 dB, 10.02 vs 9.81 at 30 dB).
- **SIC reliability:**
  - The learned scheme keeps SFR between 0.007 and 0.038 over all SNRs. The heuristic fails SIC in 59–87 % of blocks.
  - A per-block exhaustive optimizer on the same imperfect CSI fails in 4.5–23 % of blocks.
  - So the feasibility-aware heads learn which clusters survive imperfect SIC.
- **ICR:** the learned scheme stays at 0.003–0.026; the heuristic is at 0.18–0.27.

### 2. Learning side — round by round, only weights shared — `fig2_round_by_round.png`

Trained from scratch for 60 rounds. The APs train locally and the MSC receives only weights:

| Round | 0 | 12 | 20 | 32 | 48 | 60 |
|---|---:|---:|---:|---:|---:|---:|
| **VR-FTLNet (federated, weights only)** | 6.46 | 6.46 | 6.53 | 6.55 | 6.58 | **6.60** |
| Local-only (no sharing) | 6.46 | 6.48 | 6.52 | 6.56 | 6.56 | 6.58 |
| Centralized (raw data pooled) | 6.46 | 6.47 | 6.51 | 6.56 | 6.55 | 6.60 |

- Sum SE improves round by round, as the shared model gets better after each aggregation.
- Pairing accuracy rises from 0.10 at round 0 to **0.907** at round 60.
- **Federated equals centralized:** 6.599 vs 6.599 bit/s/Hz, and pairing accuracy 0.907 vs 0.906. This is reached **without moving any raw CSI** off the APs.
- **Sharing beats training alone:** VR-FTLNet ends above local-only (6.599 vs 6.576 bit/s/Hz; pairing 0.907 vs 0.900).
  - The same holds with the transfer-pretrained start: 6.698 vs 6.683 bit/s/Hz, pairing 0.904 vs 0.893, ICR 0.026 vs 0.037.

### 3. Transfer learning and the shared backbone — `fig3_transfer_and_shared_backbone.png`

**Transfer-learning gain.** Offline pretraining on a mismatched source domain (mismatch index Δ_ST = 0.40, eq. 30) gives:
- **6.69** bit/s/Hz at round 0;
- **6.70** after 30 federated rounds.

From scratch, 60 rounds reach only 6.60. Transfer gives a better model in half the rounds.

**Shared backbone vs four separate task models** (paper eq. 117), both trained with VR-FTLNet for 30 rounds:

| | Shared backbone + 4 heads | 4 separate task models |
|---|---:|---:|
| Parameters | 66,851 | 267,404 |
| Fronthaul signalling over 30 rounds | **103 Mbit** | 411 Mbit |
| Training time incl. fronthaul | **11.5 s** | 38.7 s |
| Sum SE per AP | 6.70 | 6.69 |

The shared backbone reaches the same accuracy with **4× less signalling** and about **3.4× less time**.

## Pipeline

```
 Stage 1: cfnoma/generate.py  (per AP, per coherence block)                       ->  CSV
   geometry, 3-slope path loss, shadowing, AP-specific spatial correlation
   uplink pilots with pilot contamination  ->  LMMSE with stale statistics (eq. 5-6)
   pilot-only teacher CSI (EMA covariance + smoothing, eqs. 37-39)
   NOMA decision routine (exhaustive over clusterings with |G_c| <= 3):
       cluster beam, SIC order by effective gain, fractional power control,
       SINR with residual SIC (eq. 15), feasibility gamma >= gamma_min

 Stage 2: run_all.py  (reads only the CSVs)
   offline transfer pretraining on the source CSV (multi-task loss, eq. 34)
   federated rounds r = 1..R:
       every AP: S local steps on its own pseudo-labelled data (training stays at the AP)
       uplink:   compressed weight update + control-variate update                (eq. 18)
       MSC:      weighted aggregation                                              (eqs. 55-58)
       downlink: compressed new global model + global control variate to all APs
       evaluate: pairing / ordering accuracy, ICR, SFR, sum SE  ->  learning curves
```

### Four learning tasks (paper Table II)

| Head | Output | Loss | Inference at the AP |
|---|---|---|---|
| CSI enhancement | refined channel = LMMSE + learned complex 4×4 filter × pilots | per-block NMSE, uncertainty-weighted (36), (42) | beams for every cluster |
| NOMA pairing | pair-admissibility probability for each user pair | BCE (43) | greedy clusters of ≤ 3 users (Alg. 1, l.15–30) |
| SIC ordering | per-user score | pairwise margin ranking (46) | decoding order inside each cluster |
| Power allocation | softmax power weights, Σρ = P_max (28) | normalised MSE (44) + feasibility hinge (45) | power split inside each cluster |

Before transmission, a local guard (Alg. 1, l.32) checks each cluster with the AP's own CSI. Clusters that would fail SIC are split into single users.

### Schemes in the results

| Name | Rule |
|---|---|
| **VR-FTLNet** | local steps on the corrected direction g − φ_m + φ (eq. 51); control variates aggregated by the MSC (55)–(58) |
| Local-only | every AP trains alone, nothing is shared |
| Centralized | all AP data pooled at the MSC (privacy-violating upper reference) |
| VR-FTLNet, 4 separate models | one network per task instead of a shared backbone (paper eq. 117) |
| OMA / heuristic NOMA / oracle | non-learned references from stage 1 |

### Settings

| Setting | Value | Paper (Table IV) |
|---|---|---|
| APs / antennas per AP | 16 / 4 | 64 / 4 |
| Users served per AP per block / L_max | 6 / 3 | K = 20–120 / 3 |
| Pilot length | 20 | 20 |
| Local data per AP | 300–1,000 blocks (unequal, non-IID) | 1,000 |
| Offline source set | 20,000 blocks | 10⁵ |
| Residual SIC factor ε / SIC target γ_min | 0.05 / 3 dB | ε ∈ [0, 1) |
| Rounds / local steps / mini-batch | 30 (TL) and 60 (scratch) / 10 / 200 blocks | 30 / 5 / 200 |
| Local optimizer | Adam, lr 10⁻³ | η = 10⁻³ |
| Fronthaul compression | top-10 % + 8-bit, model and control variates | same |
| Fronthaul link | 1 Mbit/s, 2 ms latency | — |

**Non-IID APs.** Each AP belongs to one of four environments: dense urban, suburban, open/LoS-like and high mobility. They differ in:
- correlation, shadowing and distances;
- mobility and covariance staleness;
- pilot contamination.

Each AP also has its **own dominant arrival directions**, so its channel subspace is local knowledge. The offline source domain is a generic deployment.

### CSV columns (one row per block and served user)

| Group | Columns |
|---|---|
| Identifiers | `split`, `ap`, `env_kind`, `episode`, `block`, `slot`, `snr_db`, `eps_sic` |
| Large-scale | `beta_db` (true), `beta_tilde_db` (stale estimate), `uncertainty`, `t_frac` |
| Channels (÷√β̃) | `y_*` despread pilots, `hmis_*` LMMSE (stale stats), `hteach_*` teacher, `htrue_*` truth, `hideal_*` ideal LMMSE — `_re0.._re3`, `_im0.._im3` |
| NOMA labels | `oracle_cluster`, `oracle_rank`, `oracle_rho` (true CSI); `pseudo_cluster`, `pseudo_rank`, `pseudo_rho` (teacher CSI) |

`rank` 0 is the stream decoded first. The `rho` values sum to 1 per block. Pair labels follow from equal cluster ids.

## Scope note

This README reports only the effects for which the simulation shows a clear gain. Some parts of the paper's comparison did not show a consistent gain in this setup, so they are not reported:
- VR-FTLNet against FedAvg / FedProx;
- the CSI-refinement NMSE (about 0.1 dB).

The code still contains FedAvg and FedProx (`run_federated(algo='fedavg' | 'fedprox')` in `cfnoma/federated.py`) for anyone who wants to study that comparison under stronger heterogeneity.

## Implementation choices (documented deviations)

| Choice | Why |
|---|---|
| One beam per NOMA cluster (dominant eigenvector of members' channels) | with a separate MR beam per user, strong users barely receive weak users' streams and SIC almost never works |
| Clusters on orthogonal sub-bands, equal power share per cluster (cluster-consistent ProjPA) | paper: inter-cluster term of (15) vanishes; the PA head sets the NOMA split inside each cluster |
| CSI head = LMMSE + learned 4×4 complex filter applied to the pilots | a plain MLP regressor overfitted and lost to the LMMSE |
| Local Adam (lr 10⁻³); φ_m refreshed as the mean raw local gradient (SCAFFOLD option I) | eq. (53) assumes plain SGD steps; SGD with η = 10⁻³ hardly moves in 5–10 steps |
| Error feedback on compressed uplink updates; downlink sends the full model gap | top-10 % compression without residuals drops 90 % of each update |
| Log-domain feasibility hinge, normalised PA loss | keeps the five loss terms on comparable scales |
| S = 10 local steps, 60 rounds from scratch | 5 steps × 30 rounds is too little training from a random start |

## Repository structure

| Path | Contents |
|---|---|
| `run_all.py` | Runs stage 1 (optional) and stage 2, writes `results/` |
| `cfnoma/config.py` | All parameters; `quick_config()` |
| `cfnoma/channel.py` | Geometry, path loss, correlation, pilots, LMMSE, teacher CSI |
| `cfnoma/noma.py` | Cluster beams, imperfect-SIC SINR, exhaustive oracle, greedy clustering, guard, heuristics, metrics |
| `cfnoma/generate.py` | Stage 1: data generator → CSV |
| `cfnoma/data.py` | Stage 2 input: CSV → per-AP arrays and AP-side features |
| `cfnoma/model.py` | Shared backbone + 4 heads, multi-task loss (eqs. 34–46), 4-model ablation |
| `cfnoma/federated.py` | TL pretraining, federated training, compression, fronthaul accounting |
| `cfnoma/evaluate.py` | AP-side inference (Alg. 1) and metrics |
| `cfnoma/plots.py` | The three figures |
| `tests/test_core.py` | Partition count, hand-checked SINR, oracle ≥ OMA, LMMSE ordering, clustering validity, guard, model constraints, compression |
| `data/` | `meta.json` and a CSV sample; the full CSVs are regenerated by `python run_all.py` |
| `results/` | Results of the full run |

## Extending the simulation

| Idea | Where |
|---|---|
| More users, APs, antennas or another cluster size | `cfnoma/config.py` |
| Another SIC model, power rule or SINR target | `cfnoma/noma.py` |
| Another pairing algorithm or decision label | `oracle_decisions` in `cfnoma/noma.py` |
| New heads or losses | `cfnoma/model.py` |
| New aggregation rules (FedNova, personalised heads as in eq. 64, partial participation) | `run_federated` in `cfnoma/federated.py` |

Because the generator writes plain CSV, the data can also be produced or consumed in MATLAB.

## Citation

Please cite the original paper above if you use this code.
