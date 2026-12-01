"""Downlink NOMA at one AP: cluster beams, imperfect-SIC SINR (paper eqs. 12, 15), oracle clustering /
SIC order / power allocation, greedy clustering from pair probabilities (Alg. 1 l.15-30), heuristic
baselines and the reliability metrics (ICR, SFR, sum SE; paper Section VI).

Conventions
* Users of one cluster share one unit-norm beam w_c: the dominant eigenvector of the members' normalised
  channel estimates (MR for a single user). Effective gain g_u = SNR |h_u^H w_c|^2 (paper eq. 12 with
  w_{m,k} = w_c for k in cluster c).
* Clusters are served on orthogonal sub-bands (paper: then the inter-cluster term of (15) vanishes).
  With |C| clusters each gets 1/|C| of the band; rho_k are per-AP power weights (sum 1 = P_max, eq. 28),
  so stream k's power spectral density is rho_k |C| (noise PSD 1 after normalisation).
* rank 0 = weakest user = stream decoded first. User u decodes every stream with rank <= rank(u); each
  SIC step (rank < rank(u)) must reach gamma_min, otherwise SIC fails and u's rate is 0 (eq. 15 with
  residual factor epsilon for already-cancelled streams).
"""
import itertools
import numpy as np


def cluster_beams(h_dec, cid):
    """Unit-norm beam per user = beam of its cluster (B,K,N)."""
    B, K, N = h_dec.shape
    hn = h_dec / np.maximum(np.linalg.norm(h_dec, axis=-1, keepdims=True), 1e-12)
    W = np.zeros_like(h_dec)
    for c in range(K):
        m = (cid == c)
        if not m.any():
            continue
        S = np.einsum('bk,bkn,bkp->bnp', m, hn, np.conj(hn))                   # sum of members' outer products
        _, V = np.linalg.eigh(S)
        w = V[..., -1]
        W = np.where(m[..., None], w[:, None, :], W)
    return W


def effective_gains(h_true, h_dec, cid, snr_db):
    W = cluster_beams(h_dec, cid)
    g = np.abs(np.einsum('bkn,bkn->bk', np.conj(h_true), W)) ** 2
    return g * 10 ** (np.asarray(snr_db, float) / 10)[:, None]


def sic_sinr(g, cid, rank, rho, eps):
    """gamma[b,u,j] = SINR of user u decoding stream j (same cluster); NaN elsewhere."""
    n_cl = np.array([len(np.unique(c)) for c in cid])
    p = rho * n_cl[:, None]
    eps = np.broadcast_to(np.asarray(eps, float), (cid.shape[0],))[:, None, None]
    same = cid[:, :, None] == cid[:, None, :]
    rq, rj = rank[:, None, None, :], rank[:, None, :, None]
    sameq = same[:, :, None, :]
    pg = p[:, None, None, :] * g[:, :, None, None]                              # p_q g_u
    den = (pg * (sameq & (rq > rj))).sum(-1) + eps * (pg * (sameq & (rq < rj))).sum(-1) + 1.0
    gam = p[:, None, :] * g[:, :, None] / den
    return np.where(same, gam, np.nan), n_cl


def sic_eval(g, cid, rank, rho, eps, gmin):
    """Own-stream SINR, SIC failure per user, rate (bit/s/Hz) and invalid clusters per block."""
    K = cid.shape[1]
    gam, n_cl = sic_sinr(g, cid, rank, rho, eps)
    same = cid[:, :, None] == cid[:, None, :]
    step = same & (rank[:, None, :] < rank[:, :, None])
    fail = (step & (np.nan_to_num(gam, nan=np.inf) < gmin)).any(-1)
    own = gam[:, np.arange(K), np.arange(K)]
    rate = np.where(fail, 0.0, np.log2(1 + own)) / n_cl[:, None]
    invalid = np.zeros(cid.shape[0], int)
    for c in range(K):
        invalid += ((cid == c) & fail).any(1)
    return {'rate': rate, 'fail': fail, 'own_sinr': own, 'n_clusters': n_cl, 'invalid_clusters': invalid}


# ------------------------------------------------------------------ oracle (exhaustive)
def partitions(items, lmax):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for k in range(0, min(lmax - 1, len(rest)) + 1):
        for comb in itertools.combinations(rest, k):
            remaining = [x for x in rest if x not in comb]
            for p in partitions(remaining, lmax):
                yield [(first,) + comb] + p


def _cluster_value(h_true, h_dec, snr_db, S, alphas, eps, gmin):
    """Best fractional-power split for cluster S on all blocks: value, power fractions, ranks.
    Beam and SIC order come from h_dec; the value uses h_true (oracle: h_dec = h_true)."""
    B = h_true.shape[0]
    s = len(S)
    cid = np.zeros((B, s), int)
    g_dec = effective_gains(h_dec[:, S], h_dec[:, S], cid, snr_db)
    g = effective_gains(h_true[:, S], h_dec[:, S], cid, snr_db)
    ranks = np.argsort(np.argsort(g_dec, 1), 1)                                 # weak -> strong
    best_v, best_f = np.full(B, -np.inf), np.zeros((B, s))
    for a in alphas:
        f = np.maximum(g_dec, 1e-12) ** (-a)
        f = f / f.sum(1, keepdims=True)
        ev = sic_eval(g, cid, ranks, f, eps, gmin)
        v = np.where(ev['fail'].any(1), -np.inf, ev['rate'].sum(1))
        better = v > best_v
        best_v = np.where(better, v, best_v)
        best_f = np.where(better[:, None], f, best_f)
    return best_v, best_f, ranks


def oracle_decisions(h_true, h_dec, snr_db, cfg, eps=None):
    """Exhaustive search over clusterings with |G_c| <= L_max (paper's feasibility-driven routine).
    With h_dec = h_true this is the oracle; with h_dec = teacher CSI it is the AP-computable
    pseudo-label routine (decision and evaluation both on the teacher CSI)."""
    B, K = h_true.shape[:2]
    gmin = 10 ** (cfg.gamma_min_db / 10)
    subsets = [S for s in range(1, cfg.l_max + 1) for S in itertools.combinations(range(K), s)]
    vals, fracs, rks = {}, {}, {}
    for S in subsets:
        vals[S], fracs[S], rks[S] = _cluster_value(h_true, h_dec, snr_db, list(S), cfg.alpha_grid,
                                                   cfg.eps_sic if eps is None else eps, gmin)
    parts = list(partitions(list(range(K)), cfg.l_max))
    V = np.stack([sum(vals[S] for S in P) / len(P) for P in parts], 1)
    best = V.argmax(1)
    cid, rank, rho = np.zeros((B, K), int), np.zeros((B, K), int), np.zeros((B, K))
    for pi, P in enumerate(parts):
        sel = np.where(best == pi)[0]
        if not len(sel):
            continue
        for c, S in enumerate(P):
            S = list(S)
            cid[np.ix_(sel, S)] = c
            rank[np.ix_(sel, S)] = rks[tuple(S)][sel]
            rho[np.ix_(sel, S)] = fracs[tuple(S)][sel] / len(P)
    return cid, rank, rho, V[np.arange(B), best]


# ------------------------------------------------------------------ learned / heuristic decisions
def greedy_clusters(prob, tau, lmax):
    """Algorithm 1, lines 15-30: greedy pairing from pair probabilities, optional third user."""
    B, K = prob.shape[:2]
    cid = np.zeros((B, K), int)
    for b in range(B):
        P = prob[b].copy()
        np.fill_diagonal(P, -1)
        U = list(range(K))
        c = 0
        while U:
            sub = P[np.ix_(U, U)]
            i, j = np.unravel_index(sub.argmax(), sub.shape)
            if len(U) > 1 and sub[i, j] >= tau:
                grp = [U[i], U[j]]
                rest = [k for k in U if k not in grp]
                if lmax >= 3 and rest:
                    sc = [(P[k, grp[0]] + P[k, grp[1]]) / 2 for k in rest]
                    if max(sc) >= tau:
                        grp.append(rest[int(np.argmax(sc))])
            else:
                grp = [U[0]]
            for k in grp:
                cid[b, k] = c
                U.remove(k)
            c += 1
    return cid


def ranks_from_scores(cid, scores):
    """Within each cluster: higher score = decoded earlier (rank 0)."""
    B, K = cid.shape
    rank = np.zeros((B, K), int)
    for c in range(K):
        m = cid == c
        s = np.where(m, scores, -np.inf)
        r = np.argsort(np.argsort(-s, 1), 1)
        rank = np.where(m, r, rank)
    return rank


def relabel(cid):
    out = np.empty_like(cid)
    for b in range(cid.shape[0]):
        out[b] = np.unique(cid[b], return_inverse=True)[1]
    return out


def repair(g_hat, cid, rank, rho, cfg, eps=None):
    """Local guard (Alg. 1, l.32): clusters predicted SIC-infeasible with the AP's own CSI are split into
    single-user clusters (conservative fallback). Power weights are kept."""
    gmin = 10 ** (cfg.gamma_min_db / 10)
    ev = sic_eval(g_hat, cid, rank, rho, cfg.eps_sic if eps is None else eps, gmin)
    B, K = cid.shape
    new = cid.copy()
    for c in range(K):
        bad = ((cid == c) & ev['fail']).any(1)
        for b in np.where(bad)[0]:
            for i, k in enumerate(np.where(cid[b] == c)[0]):
                new[b, k] = K + 10 * c + i
    new = relabel(new)
    size = (new[:, :, None] == new[:, None, :]).sum(-1)
    return new, np.where(size == 1, 0, rank)


def equal_cluster_power(rho, cid):
    """Re-project power so every cluster keeps an equal share after the guard split clusters."""
    n_cl = cid.max(1) + 1
    tot = np.zeros_like(rho)
    for c in range(cid.shape[1]):
        m = cid == c
        tot = np.where(m, (rho * m).sum(1, keepdims=True), tot)
    return rho / np.maximum(tot, 1e-12) / n_cl[:, None]


def heuristic_decisions(h_hat, snr_db, cfg, corr_min=0.5, disparity_db=3.0):
    """Conventional NOMA clustering (correlation-based, in the spirit of the paper's k-means baselines):
    greedily group users whose estimated channels are spatially aligned (normalised correlation >= corr_min)
    and whose gains differ by >= disparity_db; SIC order by estimated effective gain; fixed power split
    (0.6, 0.3, 0.1) weak -> strong; no learning, no feasibility guard."""
    B, K = h_hat.shape[:2]
    hn = h_hat / np.maximum(np.linalg.norm(h_hat, axis=-1, keepdims=True), 1e-12)
    corr = np.abs(np.einsum('bin,bjn->bij', np.conj(hn), hn)) ** 2
    g = 10 * np.log10(np.maximum(np.sum(np.abs(h_hat) ** 2, -1), 1e-12))
    disparity = np.abs(g[:, :, None] - g[:, None, :]) >= disparity_db
    score = np.where(disparity, corr, 0.0)
    cid = greedy_clusters(score, corr_min, cfg.l_max)
    g_eff = effective_gains(h_hat, h_hat, cid, snr_db)
    rank = np.zeros((B, K), int)
    for c in range(K):
        m = cid == c
        r = np.argsort(np.argsort(np.where(m, g_eff, np.inf), 1), 1)
        rank = np.where(m, r, rank)
    split = np.asarray(cfg.fixed_split)
    size = (cid[:, :, None] == cid[:, None, :]).sum(-1)
    norm = np.array([split[:s].sum() for s in range(1, len(split) + 1)])[size - 1]
    n_cl = cid.max(1) + 1
    rho = split[np.minimum(rank, len(split) - 1)] / norm / n_cl[:, None]
    return cid, rank, rho


def oma_decisions(B, K):
    return np.tile(np.arange(K), (B, 1)), np.zeros((B, K), int), np.full((B, K), 1.0 / K)
