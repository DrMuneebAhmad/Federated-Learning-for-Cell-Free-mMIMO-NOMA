"""Stage 1 — NOMA data generator. Simulates the CF-mMIMO-NOMA signal chain at every AP and exports
CSV files that the learning stage reads (nothing else is shared between the two stages).

For every coherence block and every served user it stores:
* AP-observable inputs: despread pilots y, stale large-scale estimate beta~, the mismatched-statistics
  LMMSE estimate (eq. 5-6 with R~), the pilot-only teacher estimate (eqs. 37-39), its uncertainty and
  the SNR;
* simulation-only truth: the true channel h and the ideal-statistics LMMSE (for evaluation);
* NOMA decision labels from the feasibility-driven exhaustive routine (power allocation, user pairing /
  clustering, SIC ordering, interference via the imperfect-SIC SINR of eq. 15):
    oracle_*  — computed on the TRUE channel (offline TL supervision + evaluation reference, eq. 32-33)
    pseudo_*  — computed on the AP's own teacher CSI (the local pseudo-labels used for federated
                fine-tuning, eqs. 40-41; no ground truth involved).
Channels are stored normalised by sqrt(beta~) so their scale is O(1).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .channel import sample_environment, generate_ap_blocks
from .noma import oracle_decisions

CH = ('y', 'h_mis', 'h_teach', 'h', 'h_ideal')
CH_NAME = {'y': 'y', 'h_mis': 'hmis', 'h_teach': 'hteach', 'h': 'htrue', 'h_ideal': 'hideal'}


def label_blocks(d, cfg):
    o = oracle_decisions(d['h'], d['h'], d['snr_db'], cfg, eps=d['eps_sic'])
    p = oracle_decisions(d['h_teach'], d['h_teach'], d['snr_db'], cfg, eps=d['eps_sic'])
    return o, p


def to_frame(d, labels, split, ap, env_kind, cfg):
    B, K, N = d['h'].shape
    (oc, orank, orho, _), (pc, prank, prho, _) = labels
    scale = np.sqrt(d['beta_tilde'])[..., None]
    cols = {
        'split': split, 'ap': ap, 'env_kind': env_kind,
        'episode': np.repeat(d['episode'], K), 'block': np.repeat(d['block'], K),
        'slot': np.tile(np.arange(K), B), 'snr_db': np.repeat(d['snr_db'], K),
        'eps_sic': np.repeat(d['eps_sic'], K),
        'beta_db': 10 * np.log10(d['beta']).ravel(), 'beta_tilde_db': 10 * np.log10(d['beta_tilde']).ravel(),
        'uncertainty': d['unc'].ravel(), 't_frac': np.repeat(d['block'] / cfg.episode_len, K),
    }
    for key in CH:
        v = (d[key] / scale).reshape(B * K, N)
        for n in range(N):
            cols[f'{CH_NAME[key]}_re{n}'] = v[:, n].real
            cols[f'{CH_NAME[key]}_im{n}'] = v[:, n].imag
    for pre, (c, r, rho) in (('oracle', (oc, orank, orho)), ('pseudo', (pc, prank, prho))):
        cols[f'{pre}_cluster'] = c.ravel()
        cols[f'{pre}_rank'] = r.ravel()
        cols[f'{pre}_rho'] = rho.ravel()
    return pd.DataFrame(cols)


def generate_all(cfg, out_dir, log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    meta = {'config': json.loads(cfg.to_json()), 'aps': []}
    # ---- offline source domain (transfer pretraining): many broad random environments ----
    frames, per_env = [], 100
    for e in range(int(np.ceil(cfg.n_source_blocks / per_env))):
        env = sample_environment(rng, broad=True)
        d = generate_ap_blocks(rng, env, per_env, cfg)
        frames.append(to_frame(d, label_blocks(d, cfg), 'source', -1, -1, cfg))
    src = pd.concat(frames, ignore_index=True)
    log(f'  source: {len(src) // cfg.k_local} blocks')
    # ---- target APs: one non-IID environment each ----
    tr, te = [], []
    for m in range(cfg.n_ap):
        env = sample_environment(rng)
        n_m = int(rng.integers(cfg.n_train_min, cfg.n_train_max + 1))
        d = generate_ap_blocks(rng, env, n_m, cfg)
        tr.append(to_frame(d, label_blocks(d, cfg), 'train', m, env['kind'], cfg))
        for snr in cfg.snr_test_db:
            d = generate_ap_blocks(rng, env, cfg.n_test_blocks, cfg, snr_db=float(snr))
            te.append(to_frame(d, label_blocks(d, cfg), 'test', m, env['kind'], cfg))
        meta['aps'].append({'ap': m, 'n_train_blocks': n_m, **{k: np.asarray(v).tolist() for k, v in env.items()}})
        log(f'  AP {m:2d}: env {env["kind"]} ({["dense urban", "suburban", "open/LoS-like", "high mobility"][env["kind"]]}), {n_m} train blocks')
    tr, te = pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)
    fmt = '%.6g'
    src.to_csv(out / 'source.csv.gz', index=False, float_format=fmt)
    tr.to_csv(out / 'target_train.csv.gz', index=False, float_format=fmt)
    te.to_csv(out / 'target_test.csv.gz', index=False, float_format=fmt)
    tr.head(60 * cfg.k_local).to_csv(out / 'sample_target_train.csv', index=False, float_format=fmt)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return meta
