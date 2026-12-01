"""All parameters in one place (paper Table IV, scaled for a CPU run)."""
from dataclasses import dataclass, asdict, replace
import json


@dataclass(frozen=True)
class Config:
    # ---------------- network (paper: M = 64 APs, N_m = 4, L_max = 3) ----------------
    n_ap: int = 16                   # access points = federated clients
    n_ant: int = 4                   # antennas per AP (N_m)
    k_local: int = 6                 # users served by each AP per block (|K_m[n]|)
    l_max: int = 3                   # NOMA users per cluster
    tau_p: int = 20                  # pilot length (paper: 20 symbols)
    ul_offset_db: float = -10.0      # UE pilot power relative to the AP downlink SNR
    # ---------------- NOMA / SIC ----------------
    eps_sic: float = 0.05            # residual SIC factor epsilon (paper: [0, 1); 0 = perfect)
    gamma_min_db: float = 3.0        # SINR target for every SIC decoding step
    alpha_grid: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)   # fractional power-control exponents (oracle PA)
    fixed_split: tuple = (0.6, 0.3, 0.1)              # paper's fixed NOMA split (weak -> strong)
    # ---------------- data ----------------
    episode_len: int = 25            # coherence blocks per user drop (large-scale interval)
    snr_train_db: tuple = (0.0, 30.0)
    snr_test_db: tuple = (0, 5, 10, 15, 20, 25, 30)
    snr_main_db: float = 20.0        # paper's main operating point
    n_source_blocks: int = 20_000    # offline TL set (paper N_pre = 1e5)
    n_train_min: int = 300           # local samples per AP vary (non-IID volume), paper: 1000/AP
    n_train_max: int = 1000
    n_test_blocks: int = 200         # per AP and per test SNR
    # ---------------- learning (paper Table IV) ----------------
    d_hidden: int = 128
    d_embed: int = 64
    pre_epochs: int = 25             # offline TL pretraining epochs
    pre_lr: float = 1e-3             # Adam for offline pretraining
    fl_lr: float = 1e-3              # eta of the local optimizer (Adam at each AP), paper Table IV
    local_steps: int = 10            # S local steps per round (paper: 5)
    rounds: int = 30                 # federated rounds after transfer initialisation (paper: r = 0 ... 30)
    rounds_cold: int = 60            # cold-start (no transfer) federated rounds
    eval_every: int = 3
    batch: int = 200                 # coherence blocks per mini-batch
    loss_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)   # w1..w5: CSI, pair, PA, feasibility, order
    tau_pair: float = 0.5
    mu_prox: float = 1e-2
    uncertainty_floor: float = 1e-6  # delta in eq. (42)
    # ---------------- fronthaul (paper eqs. 18-20) ----------------
    chi_theta: float = 0.10          # retained ratio of model updates
    chi_phi: float = 0.10            # retained ratio of control-variate updates
    bits_q: int = 8                  # bits per retained entry
    header_bits: int = 256
    fronthaul_bps: float = 1e6       # C_fh per AP
    fronthaul_latency_s: float = 2e-3
    error_feedback: bool = True      # keep the compression residual locally (see README)
    seed: int = 2026

    @property
    def n_pairs(self):
        return self.k_local * (self.k_local - 1) // 2

    def to_json(self):
        return json.dumps(asdict(self), indent=2)


def quick_config():
    return replace(Config(), n_ap=6, n_source_blocks=3000, n_train_min=200, n_train_max=400,
                   n_test_blocks=60, pre_epochs=4, rounds=6, rounds_cold=6, eval_every=2,
                   snr_test_db=(0, 10, 20, 30))
