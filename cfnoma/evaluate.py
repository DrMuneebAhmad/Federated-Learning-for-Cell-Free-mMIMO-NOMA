"""AP-side inference pipeline (Algorithm 1, lines 11-33) and the paper's metrics (Section VI):
CSI NMSE, pairing accuracy (106), ordering accuracy, invalid cluster rate (ICR, before repair),
SIC failure rate (SFR, after the local guard) and sum spectral efficiency."""
import numpy as np
import torch
from .noma import (effective_gains, sic_eval, greedy_clusters, ranks_from_scores, repair, equal_cluster_power,
                   heuristic_decisions, oma_decisions)


def predict(model, blocks):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(blocks.features)
        base = torch.as_tensor(np.concatenate([blocks.hmis_n.real, blocks.hmis_n.imag], -1).astype(np.float32))
        y = torch.as_tensor(np.concatenate([blocks.y_n.real, blocks.y_n.imag], -1).astype(np.float32))
        o = model(x, base, y)
    N = blocks.N
    csi = o['csi'].numpy().astype(float)
    h_n = csi[..., :N] + 1j * csi[..., N:]
    return {'h': h_n * np.sqrt(blocks.beta_tilde)[..., None], 'prob': torch.sigmoid(o['pair_logit']).numpy(),
            'score': o['score'].numpy(), 'rho': o['rho'].numpy().astype(float)}


def project_power(rho, cid):
    """ProjPA (Alg. 1, l.33) made cluster-consistent: every scheduled cluster gets an equal share of P_max
    (clusters use equal orthogonal sub-bands) and the PA head's softmax output sets the split inside it."""
    n_cl = cid.max(1) + 1
    tot = np.zeros_like(rho)
    for c in range(cid.shape[1]):
        m = cid == c
        tot = np.where(m, (rho * m).sum(1, keepdims=True), tot)
    return rho / np.maximum(tot, 1e-12) / n_cl[:, None]


def nmse(h_hat, h):
    return float(np.sum(np.abs(h_hat - h) ** 2) / np.sum(np.abs(h) ** 2))


def decision_metrics(blocks, h_dec, cid, rank, rho, cfg, guard=True, guard_eps=None):
    """ICR before the guard, then SFR and sum SE after it (true channels, beams from h_dec)."""
    gmin = 10 ** (cfg.gamma_min_db / 10)
    g_true = effective_gains(blocks.htrue, h_dec, cid, blocks.snr_db)
    ev0 = sic_eval(g_true, cid, rank, rho, blocks.eps, gmin)
    icr = ev0['invalid_clusters'].sum() / ev0['n_clusters'].sum()
    noma_frac = float(np.mean(ev0['n_clusters'] < cid.shape[1]))
    if guard:
        g_hat = effective_gains(h_dec, h_dec, cid, blocks.snr_db)
        cid, rank = repair(g_hat, cid, rank, rho, cfg, eps=guard_eps)
        rho = equal_cluster_power(rho, cid)
        g_true = effective_gains(blocks.htrue, h_dec, cid, blocks.snr_db)
    ev = sic_eval(g_true, cid, rank, rho, blocks.eps, gmin)
    return {'icr': float(icr), 'sfr': float(ev['fail'].any(1).mean()), 'sum_se': float(ev['rate'].sum(1).mean()),
            'noma_block_fraction': noma_frac}


def evaluate_model(model, blocks, cfg):
    p = predict(model, blocks)
    K = cfg.k_local
    iu = np.triu_indices(K, 1)
    same_or = blocks.oracle_cluster[:, :, None] == blocks.oracle_cluster[:, None, :]
    pair_acc = float(np.mean((p['prob'][:, iu[0], iu[1]] >= cfg.tau_pair) == same_or[:, iu[0], iu[1]]))
    # ordering accuracy: pairwise accord with the oracle order inside oracle clusters
    r = blocks.oracle_rank
    m = same_or & (r[:, :, None] < r[:, None, :])
    ord_acc = float(np.mean((p['score'][:, :, None] > p['score'][:, None, :])[m])) if m.any() else np.nan
    cid = greedy_clusters(p['prob'], cfg.tau_pair, cfg.l_max)
    rank = ranks_from_scores(cid, p['score'])
    rho = project_power(p['rho'], cid)
    out = {'nmse': nmse(p['h'], blocks.htrue), 'pair_acc': pair_acc, 'ord_acc': ord_acc}
    out.update(decision_metrics(blocks, p['h'], cid, rank, rho, cfg))
    return out


def evaluate_baselines(blocks, cfg):
    """Non-learning references on the same blocks."""
    res = {}
    B, K = blocks.B, cfg.k_local
    res['OMA (mismatched LMMSE CSI)'] = decision_metrics(blocks, blocks.hmis, *oma_decisions(B, K), cfg, guard=False)
    res['Heuristic NOMA (correlation clustering, fixed split)'] = decision_metrics(
        blocks, blocks.hmis, *heuristic_decisions(blocks.hmis, blocks.snr_db, cfg), cfg, guard=False)
    res['Exhaustive optimizer on teacher CSI'] = decision_metrics(
        blocks, blocks.hteach, blocks.pseudo_cluster, blocks.pseudo_rank, blocks.pseudo_rho, cfg, guard=False)
    res['Oracle (true CSI, exhaustive)'] = decision_metrics(
        blocks, blocks.htrue, blocks.oracle_cluster, blocks.oracle_rank, blocks.oracle_rho, cfg, guard=False)
    for k in res:
        res[k]['nmse'] = {'OMA (mismatched LMMSE CSI)': nmse(blocks.hmis, blocks.htrue),
                          'Heuristic NOMA (correlation clustering, fixed split)': nmse(blocks.hmis, blocks.htrue),
                          'Exhaustive optimizer on teacher CSI': nmse(blocks.hteach, blocks.htrue),
                          'Oracle (true CSI, exhaustive)': 0.0}[k]
    res['_csi'] = {'LMMSE, mismatched statistics': nmse(blocks.hmis, blocks.htrue),
                   'Teacher (pilot-only, eqs. 37-39)': nmse(blocks.hteach, blocks.htrue),
                   'LMMSE, ideal statistics': nmse(blocks.hideal, blocks.htrue)}
    return res
