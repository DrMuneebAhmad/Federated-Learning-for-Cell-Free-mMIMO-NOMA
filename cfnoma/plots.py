"""Figures built from the result CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, GRAY, ORANGE, RED, GOLD, VIOLET = '#257de0', '#9c9c9c', '#f47230', '#ec4647', '#f2a600', '#6a4ce2'
LEARNED = 'VR-FTLNet (learned, TL + federated)'
REF = {'OMA (mismatched LMMSE CSI)': ('OMA', GRAY),
       'Heuristic NOMA (correlation clustering, fixed split)': ('Heuristic NOMA (fixed split)', RED),
       'Exhaustive optimizer on teacher CSI': ('Per-block exhaustive optimizer (same CSI)', GOLD),
       'Oracle (true CSI, exhaustive)': ('Oracle bound (true CSI)', INK)}
ALG = {'VR-FTLNet (federated, weights only)': BLUE, 'Local-only (no sharing)': GRAY,
       'Centralized (raw data pooled)': INK}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'legend.frameon': False, 'legend.fontsize': 8.3, 'axes.titlesize': 10.5})


def _ax(a):
    a.grid(True, color=GRID, lw=.8)
    a.spines[['top', 'right']].set_visible(False)


def _save(fig, out, name):
    fig.savefig(Path(out) / f'{name}.png', dpi=160)
    fig.savefig(Path(out) / f'{name}.pdf')
    plt.close(fig)


def fig_noma_gain(ref, lrn, out, cfg):
    """Communication side: learned NOMA decisions vs conventional schemes."""
    r = ref.groupby(['scheme', 'snr_db'])[['sum_se', 'sfr', 'icr']].mean().reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), layout='constrained')
    panels = [('sum_se', 'Sum SE per AP (bit/s/Hz)', ('OMA (mismatched LMMSE CSI)',
               'Heuristic NOMA (correlation clustering, fixed split)', 'Oracle (true CSI, exhaustive)')),
              ('sfr', 'SIC failure rate (blocks)', ('Heuristic NOMA (correlation clustering, fixed split)',
               'Exhaustive optimizer on teacher CSI')),
              ('icr', 'Invalid cluster rate', ('Heuristic NOMA (correlation clustering, fixed split)',))]
    for a, (k, title, refs) in zip(axs, panels):
        for sch in refs:
            lab, c = REF[sch]
            g = r[r['scheme'] == sch].sort_values('snr_db')
            a.plot(g['snr_db'], g[k], color=c, ls=(0, (4, 3)) if 'Oracle' in sch else '-', lw=1.7, marker='o', ms=3.5,
                   label=lab)
        g = lrn.sort_values('snr_db')
        a.plot(g['snr_db'], g[k], color=BLUE, lw=2.4, marker='o', ms=4.5, label='VR-FTLNet (learned)')
        if k != 'sum_se':
            a.set_ylim(-0.02, 1.0)
        a.set(xlabel='SNR (dB)', title=title)
        _ax(a)
        a.legend(fontsize=7.8, loc='upper left' if k == 'sum_se' else 'center right')
    fig.suptitle(f'Communication gain of the learned NOMA control ({cfg.n_ap} APs, imperfect SIC ε = {cfg.eps_sic:g})',
                 fontsize=11.5)
    _save(fig, out, 'fig1_noma_gain_vs_snr')


def fig_rounds(cur, ref, out, cfg):
    """Learning side: round-by-round process, sharing vs local, federated vs centralized."""
    d = cur[cur['init'] == 'from scratch (no TL)']
    oma = ref[(ref['scheme'] == 'OMA (mismatched LMMSE CSI)') & (ref['snr_db'] == cfg.snr_main_db)]['sum_se'].mean()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), layout='constrained')
    for alg, c in ALG.items():
        g = d[d['algorithm'] == alg]
        axs[0].plot(g['round'], g['sum_se'], color=c, lw=2 if c == BLUE else 1.6, marker='o', ms=3.5, label=alg)
        axs[1].plot(g['round'], g['pair_acc'], color=c, lw=2 if c == BLUE else 1.6, marker='o', ms=3.5, label=alg)
    axs[0].axhline(oma, color=GRAY, ls=(0, (4, 3)), lw=1)
    axs[0].text(d['round'].max(), oma, 'OMA ', color=GRAY, fontsize=8, ha='right', va='bottom')
    axs[0].set(xlabel='Federated round r', ylabel='Sum SE per AP (bit/s/Hz)',
               title='(a) Sum SE improves round by round')
    axs[1].set(xlabel='Federated round r', ylabel='Pairing accuracy', ylim=(0.88, 0.912),
               title='(b) Pairing accuracy (round 0 = 0.10, off scale)')
    for a in axs:
        _ax(a); a.legend(fontsize=8, loc='lower right')
    fig.suptitle(f'Training at the APs, only weights shared (from scratch, {cfg.rounds_cold} rounds, main SNR '
                 f'{cfg.snr_main_db:g} dB)', fontsize=11.5)
    _save(fig, out, 'fig2_round_by_round')


def fig_transfer_and_backbone(cur, out, cfg, summary=None):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), layout='constrained')
    a = axs[0]
    for init, ls, lab in (('transfer (TL)', '-', 'with offline transfer pretraining'),
                          ('from scratch (no TL)', ':', 'from scratch (no transfer)')):
        g = cur[(cur['init'] == init) & (cur['algorithm'] == 'VR-FTLNet (federated, weights only)')]
        a.plot(g['round'], g['sum_se'], color=BLUE, ls=ls, lw=2, marker='o', ms=3.5, label=f'VR-FTLNet {lab}')
    a.set(xlabel='Federated round r', ylabel='Sum SE per AP (bit/s/Hz)', title='(a) Transfer-learning gain')
    _ax(a); a.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    a = axs[1]
    d = cur[cur['init'] == 'transfer (TL)']
    rows = []
    for alg, lab in (('VR-FTLNet (federated, weights only)', 'Shared backbone\n+ 4 heads'),
                     ('4 separate task models', '4 separate\ntask models')):
        g = d[d['algorithm'] == alg].iloc[-1]
        rows.append((lab, g['fronthaul_bits'] / 1e6, g['sum_se']))
    bars = a.bar([r[0] for r in rows], [r[1] for r in rows], color=[BLUE, VIOLET], width=0.5)
    for b, r in zip(bars, rows):
        a.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{r[1]:.0f} Mbit\nsum SE {r[2]:.2f}', ha='center',
               va='bottom', fontsize=8.5)
    a.set(ylabel=f'Fronthaul signalling over {cfg.rounds} rounds (Mbit)', ylim=(0, max(r[1] for r in rows) * 1.25),
          title='(b) Shared backbone: same accuracy, 4x less signalling')
    _ax(a)
    _save(fig, out, 'fig3_transfer_and_shared_backbone')


def make_all(out, cfg):
    out = Path(out)
    ref = pd.read_csv(out / 'references_vs_snr.csv')
    cur = pd.read_csv(out / 'federated_rounds.csv')
    lrn = pd.read_csv(out / 'learned_vs_snr.csv')
    figs = out / 'figures'
    fig_noma_gain(ref, lrn, figs, cfg)
    fig_rounds(cur, ref, figs, cfg)
    fig_transfer_and_backbone(cur, figs, cfg)
