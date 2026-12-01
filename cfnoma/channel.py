"""CF-mMIMO channel and pilot model as seen by one AP (paper Section II-A, eqs. 1-8, 37-39).

Every AP has its own propagation environment (non-IID across APs): spatial correlation, shadowing,
user distances, mobility (temporal correlation between blocks), covariance staleness and pilot
contamination. Users are dropped once per episode (large-scale interval) and the small-scale fading
evolves as an AR(1) process from block to block.
"""
import numpy as np

L_DB, D0, D1 = 140.7, 10.0, 50.0          # three-slope path loss (Ngo et al., 1.9 GHz)
D_REF = 100.0                             # beta is normalised to the path loss at 100 m


def pathloss_db(d):
    d = np.maximum(d, 1.0)
    pl = np.where(d > D1, -L_DB - 35 * np.log10(d / 1000),
                  np.where(d > D0, -L_DB - 15 * np.log10(D1 / 1000) - 20 * np.log10(d / 1000),
                           -L_DB - 15 * np.log10(D1 / 1000) - 20 * np.log10(D0 / 1000)))
    return pl


def corr_matrix(r, theta, n):
    """Exponential correlation R/beta = [(r e^{j theta})^{|i-j|}] (Hermitian Toeplitz)."""
    i = np.arange(n)
    d = i[None, :] - i[:, None]
    base = (r * np.exp(1j * np.asarray(theta)))[..., None, None]
    return np.where(d >= 0, base ** np.abs(d), np.conj(base) ** np.abs(d))


def sample_environment(rng, broad=False):
    """Propagation environment of one AP. broad=True draws the wider source-domain ranges (TL data)."""
    if broad:
        # offline source domain: a generic / legacy deployment (paper Sec. III-B: controlled source-target
        # mismatch). Mostly weakly correlated, slow, well-calibrated links with light pilot contamination;
        # the target APs below are more heterogeneous, so federated fine-tuning has something to adapt.
        return {'corr': rng.uniform(0.0, 0.6), 'shadow_db': rng.uniform(6, 8),
                'd_min': rng.uniform(20, 50), 'd_max': rng.uniform(250, 400),
                'ar': rng.uniform(0.95, 0.99), 'mismatch_db': rng.uniform(0.5, 2),
                'contam_prob': rng.uniform(0.2, 0.5), 'contam_db': rng.uniform(10, 15),
                'angles': rng.uniform(-np.pi, np.pi, 2), 'angle_spread': rng.uniform(0.5, 1.5)}
    kind = rng.integers(0, 4)
    presets = [  # dense urban, suburban, open/LoS-like, highway (mobile)
        dict(corr=0.9, shadow_db=10, d_min=15, d_max=200, ar=0.95, mismatch_db=4, contam_prob=0.9, contam_db=5),
        dict(corr=0.5, shadow_db=8, d_min=30, d_max=350, ar=0.97, mismatch_db=2, contam_prob=0.6, contam_db=10),
        dict(corr=0.95, shadow_db=5, d_min=40, d_max=450, ar=0.99, mismatch_db=1, contam_prob=0.4, contam_db=12),
        dict(corr=0.2, shadow_db=8, d_min=20, d_max=300, ar=0.7, mismatch_db=5, contam_prob=0.7, contam_db=6),
    ]
    env = dict(presets[kind])
    env['kind'] = int(kind)
    # AP-specific geometry: users arrive from two dominant directions (streets / corridors) around the AP,
    # so each AP has its own channel subspace -> non-IID statistics across APs (paper's heterogeneous R_mk)
    env['angles'] = rng.uniform(-np.pi, np.pi, 2)
    env['angle_spread'] = float(rng.uniform(0.1, 0.25))
    return env


def generate_ap_blocks(rng, env, n_blocks, cfg, snr_db=None):
    """Simulate n_blocks coherence blocks at one AP. Returns a dict of arrays (B, K, ...).

    snr_db=None draws one SNR per episode uniformly from cfg.snr_train_db."""
    K, N, E = cfg.k_local, cfg.n_ant, cfg.episode_len
    n_ep = int(np.ceil(n_blocks / E))
    # ---- large scale, once per episode ----
    d = rng.uniform(env['d_min'], env['d_max'], (n_ep, K))
    beta_db = pathloss_db(d) - pathloss_db(D_REF) + env['shadow_db'] * rng.standard_normal((n_ep, K))
    beta = 10 ** (beta_db / 10)
    beta_tilde = beta * 10 ** (env['mismatch_db'] * rng.standard_normal((n_ep, K)) / 10)   # stale estimate
    theta = np.asarray(env['angles'])[rng.integers(0, len(env['angles']), (n_ep, K))] \
        + env['angle_spread'] * rng.standard_normal((n_ep, K))
    R = beta[..., None, None] * corr_matrix(env['corr'], theta, N)                      # (ep,K,N,N)
    contam = rng.random((n_ep, K)) < env['contam_prob']
    beta_c = beta * 10 ** (-rng.uniform(env['contam_db'], env['contam_db'] + 10, (n_ep, K)) / 10) * contam
    Rc = (beta_c + 1e-12)[..., None, None] * corr_matrix(env['corr'], rng.uniform(-np.pi, np.pi, (n_ep, K)), N)
    snr = np.full(n_ep, snr_db, float) if snr_db is not None else rng.uniform(*cfg.snr_train_db, n_ep)
    snr_p = 10 ** ((snr + cfg.ul_offset_db) / 10) * cfg.tau_p                           # despread pilot SNR
    sq = lambda M: np.linalg.cholesky(M + 1e-12 * np.eye(N))
    LR, LRc = sq(R), sq(Rc)
    cn = lambda *s: (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / np.sqrt(2)
    a = env['ar']
    g, gc = cn(n_ep, K, N), cn(n_ep, K, N)
    # ---- fixed per-episode estimators ----
    Psi = R + Rc + (1 / snr_p)[:, None, None, None] * np.eye(N)
    W_ideal = R @ np.linalg.inv(Psi)                                                    # eq. (6), true stats
    w_mis = (beta_tilde / (beta_tilde + 1 / snr_p[:, None]))[..., None]                 # eq. (5): R~ = beta~ I
    unc = 1 - beta_tilde / (beta_tilde + 1 / snr_p[:, None])                            # tr(C~)/(N beta~), eq. (8)
    Psi_hat = (beta_tilde + 1 / snr_p[:, None])[..., None, None] * np.eye(N)            # teacher covariance prior
    h_teach = np.zeros((n_ep, K, N), complex)
    out = {k: [] for k in ('h', 'y', 'h_mis', 'h_ideal', 'h_teach')}
    b_ema, a_sm, n_prior = 0.95, 0.1, 4.0
    for t in range(E):
        if t:
            g = a * g + np.sqrt(1 - a ** 2) * cn(n_ep, K, N)
            gc = a * gc + np.sqrt(1 - a ** 2) * cn(n_ep, K, N)
        h = (LR @ g[..., None])[..., 0]
        hc = (LRc @ gc[..., None])[..., 0]
        y = h + hc + cn(n_ep, K, N) / np.sqrt(snr_p)[:, None, None]                     # eq. (3), despread pilots
        # teacher CSI (pilot-only, eqs. 37-39): exponentially weighted covariance with a stale-statistics
        # prior (weight n_prior samples), covariance-matched LMMSE, light temporal smoothing
        w_new = max(1 - b_ema, 1.0 / (n_prior + t + 1))
        Psi_hat = (1 - w_new) * Psi_hat + w_new * (y[..., :, None] * np.conj(y[..., None, :]))
        lam, V = np.linalg.eigh(Psi_hat - (1 / snr_p)[:, None, None, None] * np.eye(N))
        R_est = (V * np.maximum(lam, 0)[..., None, :]) @ np.conj(np.swapaxes(V, -1, -2))
        hc_hat = (R_est @ np.linalg.solve(Psi_hat, y[..., None]))[..., 0]
        h_teach = hc_hat if t == 0 else a_sm * h_teach + (1 - a_sm) * hc_hat
        out['h'].append(h); out['y'].append(y)
        out['h_mis'].append(w_mis * y)
        out['h_ideal'].append((W_ideal @ y[..., None])[..., 0])
        out['h_teach'].append(h_teach)
    res = {k: np.stack(v, 1).reshape(n_ep * E, K, N)[:n_blocks] for k, v in out.items()}
    rep = lambda x: np.repeat(x, E, axis=0)[:n_blocks]
    res.update(beta=rep(beta), beta_tilde=rep(beta_tilde), unc=rep(unc), snr_db=rep(snr),
               eps_sic=np.full(n_blocks, env.get('eps_sic', cfg.eps_sic)),
               episode=np.repeat(np.arange(n_ep), E)[:n_blocks], block=np.tile(np.arange(E), n_ep)[:n_blocks])
    return res
