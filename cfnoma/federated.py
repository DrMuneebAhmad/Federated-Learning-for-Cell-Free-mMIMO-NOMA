"""Offline transfer pretraining and federated fine-tuning (paper Section III-B/C, Algorithm 1).

Training happens at the APs; the MSC only aggregates (compressed) parameter differences and, for
VR-FTLNet, control-variate differences. Implemented optimisers:
  'vr'      VR-FTLNet: local steps on the corrected direction g - phi_m + phi (eq. 51), local control
            variate refreshed every round, global one aggregated (55)-(58). Local steps use Adam (lr 1e-3,
            moments kept at the AP); because eq. (53) presumes plain SGD steps, phi_m is refreshed as the mean
            raw local gradient (SCAFFOLD option I), an optimizer-independent estimate of grad F_m.
  'vr_pers' VR-FTLNet with AP-local heads (paper eq. 64-65): only the shared backbone (and its control
            variates) is aggregated and broadcast; the four task heads stay at each AP
  'fedavg'  weighted model averaging (21)
  'fedprox' FedAvg + proximal term mu/2 ||theta - theta_r||^2 (22)-(23)
  'local'   every AP trains alone (no sharing) — shows what sharing buys
  'central' all AP data pooled at the MSC (privacy-violating upper reference)
Fronthaul: magnitude top-chi sparsification + b_q-bit quantisation of every uploaded/broadcast difference
(eq. 18), with error feedback (residuals kept locally) so that dropped entries are sent later.
"""
import copy
import time
from dataclasses import replace
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from .model import VRFTLNet, SingleTaskNets, make_targets, batch_of, multitask_loss


def build_model(d_in, cfg, single_task=False, seed=0):
    torch.manual_seed(seed)
    return SingleTaskNets(d_in, cfg) if single_task else VRFTLNet(d_in, cfg)


def pretrain(model, source, cfg, log=print, seed=0):
    """Offline transfer pretraining on oracle labels of the broad source domain (eq. 35)."""
    T = make_targets(source, cfg, 'oracle')
    n = T['x'].shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.pre_lr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(cfg.pre_epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, cfg.batch):
            b = batch_of(T, perm[i:i + cfg.batch])
            loss, _ = multitask_loss(model(b['x'], b['base'], b['y']), b, cfg)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(perm[i:i + cfg.batch])
        hist.append(tot / n)
        log(f'    pretrain epoch {ep + 1:2d}/{cfg.pre_epochs}: loss {tot / n:.4f}')
    return hist


# ------------------------------------------------------------------ compression (eq. 18)
def compress(v, chi, bits):
    """Top-chi magnitude sparsification + uniform b-bit quantisation. Returns decoded vector and nnz."""
    d = v.numel()
    k = max(1, int(round(chi * d)))
    if k >= d:
        idx = torch.arange(d)
    else:
        idx = torch.topk(v.abs(), k).indices
    vals = v[idx]
    scale = vals.abs().max().clamp(min=1e-12)
    levels = 2 ** (bits - 1) - 1
    q = torch.round(vals / scale * levels) / levels * scale
    out = torch.zeros_like(v)
    out[idx] = q
    return out, len(idx)


class Channel:
    """One compressed link with error feedback (residual kept at the sender)."""

    def __init__(self, d, chi, bits, ef):
        self.res, self.chi, self.bits, self.ef = torch.zeros(d), chi, bits, ef

    def send(self, v):
        x = v + self.res if self.ef else v
        out, nnz = compress(x, self.chi, self.bits)
        if self.ef:
            self.res = x - out
        return out, nnz


# ------------------------------------------------------------------ federated fine-tuning
class LocalOptimizer:
    """Adam state kept at one AP (never shared). The VR correction is added to the raw stochastic gradient
    before the Adam step: g <- g - phi_m + phi (eq. 51); FedProx adds mu (theta - theta_r) (eq. 23)."""

    def __init__(self, d, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = torch.zeros(d), torch.zeros(d), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, theta, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * mh / (vh.sqrt() + self.eps)


def local_train(model, theta0, T, cfg, rng, steps, opt, corr=None, prox=None):
    """S local steps from theta0. Returns the new parameters and the mean raw gradient (used to refresh
    the AP's control variate: SCAFFOLD 'option I', an estimate of grad F_m that does not assume SGD)."""
    vector_to_parameters(theta0.clone(), model.parameters())
    model.train()
    n = T['x'].shape[0]
    theta = theta0.clone()
    g_sum = torch.zeros_like(theta0)
    for _ in range(steps):
        idx = torch.as_tensor(rng.choice(n, min(cfg.batch, n), replace=False))
        b = batch_of(T, idx)
        loss, _ = multitask_loss(model(b['x'], b['base'], b['y']), b, cfg)
        model.zero_grad()
        loss.backward()
        g = parameters_to_vector([p.grad if p.grad is not None else torch.zeros_like(p)
                                  for p in model.parameters()]).detach()
        g_sum += g
        if corr is not None:
            g = g + corr
        if prox is not None:
            g = g + prox[0] * (theta - prox[1])
        theta = opt.step(theta, g)
        vector_to_parameters(theta, model.parameters())
    return theta.detach(), g_sum / steps


def run_federated(algo, model0, train, cfg, eval_fn, log=print, seed=0, compress_links=True, eval_every=1):
    """Runs cfg.rounds rounds. eval_fn(model_or_dict, round) -> metrics dict. Returns history rows."""
    model = copy.deepcopy(model0)
    aps = sorted(train)
    T = {m: make_targets(train[m], cfg, 'pseudo') for m in aps}
    n_m = np.array([train[m].B for m in aps], float)
    alpha = n_m / n_m.sum()
    theta = parameters_to_vector(model.parameters()).detach().clone()
    d = theta.numel()
    pers = algo == 'vr_pers'
    if pers:   # shared coordinates = backbone only (eq. 64)
        shared = torch.cat([torch.full((p.numel(),), n.startswith('backbone'), dtype=torch.bool)
                            for n, p in model.named_parameters()])
    else:
        shared = torch.ones(d, dtype=torch.bool)
    ds = int(shared.sum())
    rng = np.random.default_rng(seed)
    phi = torch.zeros(ds)
    phi_m = {m: torch.zeros(ds) for m in aps}
    chi_dl = cfg.chi_theta if compress_links else 1.0
    mk = lambda chi: Channel(ds, chi if compress_links else 1.0, cfg.bits_q, cfg.error_feedback)
    up_th = {m: mk(cfg.chi_theta) for m in aps}
    up_ph = {m: mk(cfg.chi_phi) for m in aps}
    # downlink sends the full gap (global - AP copy), which already carries everything not yet delivered,
    # so it must not add an error-feedback residual on top (that would count the gap twice)
    dn_th = Channel(ds, chi_dl, cfg.bits_q, False)
    dn_ph = Channel(ds, chi_dl, cfg.bits_q, False)
    theta_s, theta_ap, phi_ap = theta[shared].clone(), theta[shared].clone(), phi.clone()
    local_theta = {m: theta.clone() for m in aps}           # 'local': full model; 'vr_pers': local heads
    opts = {m: LocalOptimizer(d, cfg.fl_lr) for m in aps}
    opt_c = LocalOptimizer(d, cfg.fl_lr)
    pooled = None
    if algo == 'central':
        pooled = {k: torch.cat([T[m][k] for m in aps]) for k in T[aps[0]].keys()}

    def full(m, shared_part):
        v = local_theta[m].clone() if pers else theta.clone()
        v[shared] = shared_part
        return v

    def view():
        if algo == 'local':
            return _view(model, None, local_theta, 'local')
        if pers:
            return _view(model, None, {m: full(m, theta_ap) for m in aps}, 'local')
        return _view(model, full(None, theta_ap), None, algo)

    hist, t_cum, bits_cum = [], 0.0, 0.0
    hist.append({'round': 0, 'fronthaul_time_s': 0.0, 'fronthaul_bits': 0.0, **eval_fn(view(), 0)})
    for r in range(1, cfg.rounds + 1):
        t0 = time.perf_counter()
        ul_bits = []
        if algo == 'central':
            big = replace(cfg, batch=cfg.batch * len(aps))
            th, _ = local_train(model, full(None, theta_ap), pooled, big, rng, cfg.local_steps, opt_c)
            theta = th
            theta_s = theta_ap = th[shared].clone()
            ul_bits = [0.0]
        elif algo == 'local':
            for m in aps:
                local_theta[m], _ = local_train(model, local_theta[m], T[m], cfg, rng, cfg.local_steps, opts[m])
            ul_bits = [0.0]
        else:
            agg_th, agg_ph = torch.zeros(ds), torch.zeros(ds)
            for i, m in enumerate(aps):
                corr = None
                if algo in ('vr', 'vr_pers'):
                    corr = torch.zeros(d)
                    corr[shared] = phi_ap - phi_m[m]
                prox = (cfg.mu_prox, full(m, theta_ap)) if algo == 'fedprox' else None
                th_m, g_mean = local_train(model, full(m, theta_ap), T[m], cfg, rng, cfg.local_steps, opts[m],
                                           corr=corr, prox=prox)
                if pers:
                    local_theta[m] = th_m.clone()                     # heads stay at the AP
                dth, nnz_t = up_th[m].send(th_m[shared] - theta_ap)
                bits = cfg.bits_q * nnz_t + cfg.header_bits
                agg_th += alpha[i] * dth
                if algo in ('vr', 'vr_pers'):
                    new_phi_m = g_mean[shared]                          # local control variate ~ grad F_m
                    dph, nnz_p = up_ph[m].send(new_phi_m - phi_m[m])
                    phi_m[m] = new_phi_m
                    agg_ph += alpha[i] * dph
                    bits += cfg.bits_q * nnz_p
                ul_bits.append(bits)
            theta_s = theta_s + agg_th                                  # eq. (57)
            if algo in ('vr', 'vr_pers'):
                phi = phi + agg_ph                                      # eq. (58)
            dth, nnz_t = dn_th.send(theta_s - theta_ap)
            theta_ap = theta_ap + dth
            dl = cfg.bits_q * nnz_t + cfg.header_bits
            if algo in ('vr', 'vr_pers'):
                dph, nnz_p = dn_ph.send(phi - phi_ap)
                phi_ap = phi_ap + dph
                dl += cfg.bits_q * nnz_p
            ul_bits = [b + dl for b in ul_bits]
        t_compute = (time.perf_counter() - t0) / max(len(aps), 1)     # APs train in parallel
        t_link = max(ul_bits) / cfg.fronthaul_bps + 2 * cfg.fronthaul_latency_s     # eq. (20), UL+DL payload
        t_cum += t_compute + t_link
        bits_cum += float(np.sum(ul_bits))
        if r % eval_every and r != cfg.rounds:
            continue
        row = {'round': r, 'fronthaul_time_s': t_cum, 'fronthaul_bits': bits_cum, **eval_fn(view(), r)}
        hist.append(row)
        log(f'    [{algo:8s}] round {r:2d}: ' + ' '.join(f'{k}={v:.4f}' for k, v in row.items()
                                                       if k in ('nmse', 'pair_acc', 'icr', 'sfr', 'sum_se')))
    return hist, view()


def _view(model, theta, local_theta, algo):
    """Model(s) to evaluate: the broadcast global model, or one model per AP (dict)."""
    if algo == 'local':
        out = {}
        for m, th in local_theta.items():
            mm = copy.deepcopy(model)
            vector_to_parameters(th.clone(), mm.parameters())
            out[m] = mm
        return out
    mm = copy.deepcopy(model)
    vector_to_parameters(theta.clone(), mm.parameters())
    return mm
