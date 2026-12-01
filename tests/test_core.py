"""Correctness checks. Run: python -m pytest -q tests"""
from dataclasses import replace
import numpy as np
import torch
from cfnoma.config import Config, quick_config
from cfnoma.channel import sample_environment, generate_ap_blocks
from cfnoma.noma import (partitions, sic_eval, oracle_decisions, effective_gains, greedy_clusters,
                         oma_decisions, repair)
from cfnoma.model import VRFTLNet
from cfnoma.federated import compress, Channel

cfg = Config()
GMIN = 10 ** (cfg.gamma_min_db / 10)


def blocks(n=300, seed=0, snr=20.0):
    rng = np.random.default_rng(seed)
    return generate_ap_blocks(rng, sample_environment(np.random.default_rng(seed + 1)), n, cfg, snr_db=snr)


def test_partition_count():
    # set partitions of 6 users with blocks of size <= 3: Bell(6) = 203 minus 37 with a block >= 4
    assert len(list(partitions(list(range(6)), 3))) == 166


def test_two_user_sinr_by_hand():
    g = np.array([[1.0, 100.0]])                 # user 0 weak, user 1 strong, same cluster
    cid, rank, rho = np.array([[0, 0]]), np.array([[0, 1]]), np.array([[0.8, 0.2]])
    eps = 0.05
    ev = sic_eval(g, cid, rank, rho, eps, GMIN)
    assert np.isclose(ev['own_sinr'][0, 0], 0.8 * 1 / (0.2 * 1 + 1))                 # weak: strong stream is noise
    assert np.isclose(ev['own_sinr'][0, 1], 0.2 * 100 / (eps * 0.8 * 100 + 1))        # strong: residual of weak
    assert not ev['fail'].any()                                                        # 0.8*100/(0.2*100+1) > 2


def test_singletons_equal_oma_rate():
    g = np.array([[3.0, 7.0, 1.0]])
    cid, rank, rho = oma_decisions(1, 3)
    ev = sic_eval(g, cid, rank, rho, cfg.eps_sic, GMIN)
    assert np.allclose(ev['rate'], np.log2(1 + g) / 3)


def test_oracle_never_below_oma_on_true_channels():
    d = blocks()
    cid, rank, rho, v = oracle_decisions(d['h'], d['h'], d['snr_db'], cfg)
    g = effective_gains(d['h'], d['h'], cid, d['snr_db'])
    ev = sic_eval(g, cid, rank, rho, cfg.eps_sic, GMIN)
    assert np.allclose(ev['rate'].sum(1), v)                       # stored value = executed rate
    assert not ev['fail'].any()                                     # oracle clusters are SIC-feasible
    c0, r0, p0 = oma_decisions(*cid.shape)
    oma = sic_eval(effective_gains(d['h'], d['h'], c0, d['snr_db']), c0, r0, p0, cfg.eps_sic, GMIN)['rate'].sum(1)
    assert np.all(v >= oma - 1e-9)
    assert np.allclose(rho.sum(1), 1)


def test_ideal_lmmse_beats_mismatched():
    d = blocks(1000)
    e = lambda k: np.sum(np.abs(d[k] - d['h']) ** 2)
    assert e('h_ideal') < e('h_mis')


def test_greedy_clusters_cover_each_user_once():
    rng = np.random.default_rng(3)
    p = rng.random((50, 6, 6))
    p = (p + p.transpose(0, 2, 1)) / 2
    cid = greedy_clusters(p, 0.5, 3)
    for row in cid:
        assert np.bincount(row).max() <= 3 and set(row) == set(range(row.max() + 1))


def test_guard_removes_predicted_failures():
    d = blocks(200)
    rng = np.random.default_rng(4)
    cid = rng.integers(0, 2, (200, 6))                              # deliberately bad: 2 big clusters
    from cfnoma.noma import relabel, ranks_from_scores
    cid = relabel(cid)
    rank = ranks_from_scores(cid, rng.random((200, 6)))
    rho = np.full((200, 6), 1 / 6)
    g = effective_gains(d['h'], d['h'], cid, d['snr_db'])
    new, nr = repair(g, cid, rank, rho, cfg)
    g2 = effective_gains(d['h'], d['h'], new, d['snr_db'])
    from cfnoma.noma import equal_cluster_power
    ev = sic_eval(g2, new, nr, equal_cluster_power(rho, new), cfg.eps_sic, GMIN)
    # with perfect CSI the guard leaves only clusters whose SIC steps were predicted to work
    assert ev['fail'].mean() <= sic_eval(g, cid, rank, rho, cfg.eps_sic, GMIN)['fail'].mean()


def test_model_outputs_are_valid():
    torch.manual_seed(0)
    net = VRFTLNet(20, cfg)
    x, base, y = torch.randn(7, 6, 20), torch.randn(7, 6, 8), torch.randn(7, 6, 8)
    o = net(x, base, y)
    assert torch.allclose(o['rho'].sum(-1), torch.ones(7), atol=1e-6)               # eq. (28)
    assert torch.allclose(o['pair_logit'], o['pair_logit'].transpose(1, 2))         # symmetric pairing
    with torch.no_grad():
        net.csi[-1].weight.zero_(); net.csi[-1].bias.zero_()
    assert torch.allclose(net(x, base, y)['csi'], base)                              # residual refinement


def test_compression_and_error_feedback():
    v = torch.randn(1000)
    out, nnz = compress(v, 0.1, 8)
    assert nnz == 100 and int((out != 0).sum()) <= 100
    ch = Channel(1000, 0.1, 8, True)
    sent, _ = ch.send(v)
    assert torch.allclose(sent + ch.res, v, atol=1e-6)                                # nothing is lost
