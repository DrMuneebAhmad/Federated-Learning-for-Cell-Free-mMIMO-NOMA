"""End-to-end VR-FTLNet simulation for cell-free mMIMO-NOMA.

    python run_all.py               # full run (data generation ~2 min + learning ~15 min on 2 CPU cores)
    python run_all.py --quick       # smoke run (~2 min)
    python run_all.py --reuse-data  # skip stage 1 if data/*.csv.gz exist

Stage 1  cfnoma.generate  -> data/source.csv.gz, data/target_train.csv.gz, data/target_test.csv.gz
Stage 2  learning reads ONLY those CSV files: offline transfer pretraining, federated training at the APs,
         evaluation, figures -> results/
"""
import argparse
import csv
import json
import os
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import torch

from cfnoma.config import Config, quick_config
from cfnoma.generate import generate_all
from cfnoma.data import load
from cfnoma.federated import build_model, pretrain, run_federated
from cfnoma.evaluate import evaluate_model, evaluate_baselines
from cfnoma import plots

ROOT = Path(__file__).resolve().parent
ALGOS = {'vr': 'VR-FTLNet (federated, weights only)', 'local': 'Local-only (no sharing)',
         'central': 'Centralized (raw data pooled)'}


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def mean_rows(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def mismatch_index(source, train):
    """Paper eq. (30): normalised distance between source and target feature statistics."""
    zs = source.features.reshape(-1, source.features.shape[-1])
    zt = np.concatenate([b.features.reshape(-1, b.features.shape[-1]) for b in train.values()])
    mu_s, mu_t = zs.mean(0), zt.mean(0)
    C_s, C_t = np.cov(zs.T), np.cov(zt.T)
    return float(np.linalg.norm(mu_s - mu_t) / (np.linalg.norm(mu_t) + 1e-9)
                 + np.linalg.norm(C_s - C_t) / (np.linalg.norm(C_t) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--reuse-data', action='store_true')
    args = ap.parse_args()
    cfg = quick_config() if args.quick else Config()
    data_dir = ROOT / ('data_quick' if args.quick else 'data')
    out = ROOT / ('results_quick' if args.quick else 'results')
    figs = out / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    logf = open(out / 'run_log.txt', 'w')

    def log(m):
        print(m, flush=True)
        logf.write(m + '\n'); logf.flush()

    (out / 'config.json').write_text(cfg.to_json())
    t0 = time.time()
    summary = {}

    # ------------------------------------------------------------ stage 1: data -> CSV
    if not (args.reuse_data and (data_dir / 'target_test.csv.gz').exists()):
        log('[1/6] NOMA data generator -> CSV (pairing, SIC order, power, SINR with imperfect SIC)')
        generate_all(cfg, data_dir, log=log)
    log(f'      data ready ({time.time() - t0:.0f} s)')

    # ------------------------------------------------------------ stage 2: learning from CSV only
    source, train, test = load(data_dir, cfg)
    aps = sorted(train)
    main_snr = cfg.snr_main_db if cfg.snr_main_db in cfg.snr_test_db else cfg.snr_test_db[len(cfg.snr_test_db) // 2]
    main_test = {m: test[(m, main_snr)] for m in aps}
    summary['source_target_mismatch_eq30'] = mismatch_index(source, train)

    log('[2/6] Conventional references on the test sets')
    base_rows = []
    for (m, s), b in test.items():
        for name, v in evaluate_baselines(b, cfg).items():
            if name != '_csi':
                base_rows.append({'ap': m, 'snr_db': s, 'scheme': name, **v})
    write_csv(base_rows, out / 'references_vs_snr.csv')

    def ev(model, r=None, blocks=None):
        blocks = blocks or main_test
        return mean_rows([evaluate_model(model[m] if isinstance(model, dict) else model, b, cfg)
                          for m, b in blocks.items()])

    log('[3/6] Offline transfer pretraining on the source CSV (oracle labels)')
    d_in = source.features.shape[-1]
    model_tl = build_model(d_in, cfg, seed=cfg.seed)
    pre_hist = pretrain(model_tl, source, cfg, log=log, seed=cfg.seed)
    torch.save(model_tl.state_dict(), out / 'model_tl_pretrained.pt')
    (out / 'pretrain_loss.json').write_text(json.dumps(pre_hist))

    log('[4/6] Federated training at the APs, starting from the transfer-pretrained model')
    curves, finals = [], {}
    for algo, name in ALGOS.items():
        h, mdl = run_federated(algo, model_tl, train, cfg, ev, log=log, seed=cfg.seed + 1, eval_every=cfg.eval_every)
        curves += [{'init': 'transfer (TL)', 'algorithm': name, **r} for r in h]
        finals[f'TL + {name}'] = mdl
    st_model = build_model(d_in, cfg, single_task=True, seed=cfg.seed)
    for net in st_model.nets:                                      # same TL start for each of the 4 networks
        net.load_state_dict(model_tl.state_dict())
    h, _ = run_federated('vr', st_model, train, cfg, ev, log=log, seed=cfg.seed + 1, eval_every=cfg.eval_every)
    curves += [{'init': 'transfer (TL)', 'algorithm': '4 separate task models', **r} for r in h]

    log('[5/6] Federated training from scratch (no transfer)')
    cold = build_model(d_in, cfg, seed=cfg.seed + 7)
    cfg_cold = replace(cfg, rounds=cfg.rounds_cold)
    ev_cold = max(cfg.eval_every, cfg.rounds_cold // 15)
    for algo, name in ALGOS.items():
        h, _ = run_federated(algo, cold, train, cfg_cold, ev, log=log, seed=cfg.seed + 2, eval_every=ev_cold)
        curves += [{'init': 'from scratch (no TL)', 'algorithm': name, **r} for r in h]
    write_csv(curves, out / 'federated_rounds.csv')

    log('[6/6] Final learned scheme vs SNR, figures')
    final_rows = []
    for s in cfg.snr_test_db:
        final_rows.append({'scheme': 'VR-FTLNet (learned, TL + federated)', 'snr_db': s,
                           **ev(finals['TL + ' + ALGOS['vr']], blocks={m: test[(m, s)] for m in aps})})
    write_csv(final_rows, out / 'learned_vs_snr.csv')
    plots.make_all(out, cfg)
    summary.update({'runtime_s': round(time.time() - t0, 1), 'main_snr_db': main_snr,
                    'n_parameters_shared_backbone': sum(p.numel() for p in model_tl.parameters()),
                    'n_parameters_4_separate_models': sum(p.numel() for p in st_model.parameters())})
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    log(f'Done in {summary["runtime_s"]} s -> {out}')


if __name__ == '__main__':
    main()
