"""VR-FTLNet multi-task network (paper Section III-B, eqs. 24-28) and the multi-task loss (eqs. 34-46).

Shared permutation-invariant backbone: per-user MLP embedding e_k and mean-pooled AP summary e_bar.
Four heads:
  (i)   CSI enhancement   -> refined channel (residual on the pilot-based LMMSE)       loss eq. (36)
  (ii)  NOMA pairing      -> pair-admissibility logits p_ij (symmetric)                 loss eq. (43)
  (iii) SIC ordering      -> per-user scores s_k (higher = decoded earlier)             loss eq. (46)
  (iv)  power allocation  -> logits a_k, softmax projection rho_k (sum = P_max), eq. 28 loss eq. (44)
plus the feasibility regulariser (45) computed from the predicted powers.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .noma import effective_gains


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class VRFTLNet(nn.Module):
    def __init__(self, d_in, cfg):
        super().__init__()
        h, e = cfg.d_hidden, cfg.d_embed
        self.n_ant = cfg.n_ant
        self.backbone = mlp([d_in, h, h, e])
        self.csi = mlp([2 * e, e, 2 * cfg.n_ant ** 2])       # complex N x N refinement filter
        with torch.no_grad():
            self.csi[-1].weight.mul_(0.01)
            self.csi[-1].bias.zero_()
        self.pair = mlp([3 * e, e, 1])
        self.order = mlp([2 * e, e, 1])
        self.pa = mlp([2 * e, e, 1])

    def forward(self, x, base, y):
        """x (B,K,F) features; base (B,K,2N) normalised pilot-based LMMSE estimate; y (B,K,2N) normalised
        despread pilots. CSI head: h_NN = h_LMMSE + A(context) y, with a learned complex N x N filter A
        (a model-based refinement that can absorb the AP's own channel subspace)."""
        e = F.relu(self.backbone(x))
        eb = e.mean(1, keepdim=True).expand_as(e)
        ctx = torch.cat([e, eb], -1)
        N = self.n_ant
        A = self.csi(ctx)
        Ar = A[..., :N * N].reshape(*A.shape[:-1], N, N)
        Ai = A[..., N * N:].reshape(*A.shape[:-1], N, N)
        yr, yi = y[..., :N], y[..., N:]
        csi = base + torch.cat([torch.einsum('bkij,bkj->bki', Ar, yr) - torch.einsum('bkij,bkj->bki', Ai, yi),
                                torch.einsum('bkij,bkj->bki', Ar, yi) + torch.einsum('bkij,bkj->bki', Ai, yr)], -1)
        ei, ej = e[:, :, None, :], e[:, None, :, :]
        K = e.shape[1]
        pair_in = torch.cat([(ei + ej).expand(-1, K, K, -1), (ei * ej), eb[:, :, None, :].expand(-1, K, K, -1)], -1)
        pair = self.pair(pair_in)[..., 0]
        pair = 0.5 * (pair + pair.transpose(1, 2))
        score = self.order(ctx)[..., 0]
        rho = torch.softmax(self.pa(ctx)[..., 0], -1)
        return {'csi': csi, 'pair_logit': pair, 'score': score, 'rho': rho}


class SingleTaskNets(nn.Module):
    """Ablation: four independent networks, one per task (paper eq. 117) — the user's '4 models' layout."""

    def __init__(self, d_in, cfg):
        super().__init__()
        self.nets = nn.ModuleList([VRFTLNet(d_in, cfg) for _ in range(4)])

    def forward(self, x, base, y):
        o = [n(x, base, y) for n in self.nets]
        return {'csi': o[0]['csi'], 'pair_logit': o[1]['pair_logit'], 'score': o[2]['score'], 'rho': o[3]['rho']}


# ------------------------------------------------------------------ batches
def make_targets(blocks, cfg, label='oracle'):
    """Pre-computes everything the loss needs for one Blocks set (numpy -> torch tensors)."""
    K = cfg.k_local
    cid = getattr(blocks, f'{label}_cluster')
    rank = getattr(blocks, f'{label}_rank')
    csi_ref = blocks.htrue if label == 'oracle' else blocks.hteach            # physical scale
    g = effective_gains(csi_ref, csi_ref, cid, blocks.snr_db)                   # gains under the label beams
    same = cid[:, :, None] == cid[:, None, :]
    after = same & (rank[:, None, :] > rank[:, :, None])                        # [j, q]: q decoded after j
    before = same & (rank[:, None, :] < rank[:, :, None])
    step = same & (rank[:, None, :] < rank[:, :, None])                         # [u, j]: SIC step of u
    first = same & (rank[:, :, None] < rank[:, None, :])                        # [i, j]: i decoded before j
    n_cl = (cid.max(1) + 1).astype(np.float32)
    tgt_n = blocks.htrue_n if label == 'oracle' else blocks.hteach_n
    t = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt)
    cat = lambda z: np.concatenate([z.real, z.imag], -1)
    w = 1.0 / (blocks.unc + cfg.uncertainty_floor)                              # eq. (42)
    w = w / w.mean()
    iu = np.triu_indices(K, 1)
    return {
        'x': t(blocks.features), 'base': t(cat(blocks.hmis_n)), 'y': t(cat(blocks.y_n)), 'csi_tgt': t(cat(tgt_n)),
        'csi_w': t(w if label == 'pseudo' else np.ones_like(w)), 'beta': t(blocks.beta_tilde),
        'pair_lbl': t(same[:, iu[0], iu[1]]), 'rho_ref': t(getattr(blocks, f'{label}_rho')),
        'g': t(g), 'after': t(after), 'before': t(before), 'step': t(step),
        'first': t(first), 'same': t(same & ~np.eye(K, dtype=bool)), 'n_cl': t(n_cl), 'eps': t(blocks.eps),
    }


def batch_of(T, idx):
    return {k: v[idx] for k, v in T.items()}


def multitask_loss(out, b, cfg):
    K = out['rho'].shape[1]
    w1, w2, w3, w4, w5 = cfg.loss_weights
    # (36) per-block NMSE in the physical domain (beta~ undoes the normalisation),
    #      uncertainty-weighted (42) in the online stage
    wb = b['csi_w'] * b['beta']
    err = (wb * ((out['csi'] - b['csi_tgt']) ** 2).sum(-1)).sum(1)
    ref = (wb * (b['csi_tgt'] ** 2).sum(-1)).sum(1).clamp(min=1e-12)
    l_csi = (err / ref).mean()
    # (43) pairing BCE over i<j
    iu = torch.triu_indices(K, K, 1)
    logits = out['pair_logit'][:, iu[0], iu[1]]
    l_pair = F.binary_cross_entropy_with_logits(logits, b['pair_lbl'])
    # (44) power allocation, normalised squared error
    l_pa = ((out['rho'] - b['rho_ref']) ** 2).sum() / (b['rho_ref'] ** 2).sum()
    # (45) feasibility hinge on the label clusters/orders with predicted powers (log-domain hinge)
    p = out['rho'] * b['n_cl'][:, None]
    eps = b['eps'][:, None]
    interf = (b['after'] * p[:, None, :]).sum(-1) + eps * (b['before'] * p[:, None, :]).sum(-1)   # (B,j)
    gam = p[:, None, :] * b['g'][:, :, None] / (b['g'][:, :, None] * interf[:, None, :] + 1.0)   # (B,u,j)
    gmin = 10 ** (cfg.gamma_min_db / 10)
    hinge = F.relu(np.log(gmin) - torch.log(gam + 1e-9)) * b['step']
    l_feas = hinge.sum() / b['step'].sum().clamp(min=1.0)
    # (46) SIC ordering margin ranking inside label clusters
    s = out['score']
    diff = s[:, :, None] - s[:, None, :]
    sign = b['first'] - b['first'].transpose(1, 2)
    l_ord = (F.relu(1 - diff * sign) * b['same']).sum() / b['same'].sum().clamp(min=1.0)
    total = w1 * l_csi + w2 * l_pair + w3 * l_pa + w4 * l_feas + w5 * l_ord
    return total, {'csi': l_csi.item(), 'pair': l_pair.item(), 'pa': l_pa.item(), 'feas': l_feas.item(), 'ord': l_ord.item()}
