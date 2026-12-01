"""Stage 2 input: read the generator's CSV files into per-AP block tensors."""
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = None  # filled by load(): column order of the per-user feature vector z_{m,k} (eq. 25)


def _complex(df, name, N):
    return np.stack([df[f'{name}_re{n}'].to_numpy() + 1j * df[f'{name}_im{n}'].to_numpy() for n in range(N)], -1)


class Blocks:
    """All blocks of one AP (or the source set): arrays shaped (B, K, ...)."""

    def __init__(self, df, cfg):
        K, N = cfg.k_local, cfg.n_ant
        # rows are written block by block (K consecutive rows per block); keep the file order
        assert (df['slot'].to_numpy().reshape(-1, K) == np.arange(K)).all(), 'CSV rows must be grouped per block'
        B = len(df) // K
        r = lambda a: np.asarray(a).reshape(B, K, *np.asarray(a).shape[1:])
        self.B, self.K, self.N = B, K, N
        self.snr_db = df['snr_db'].to_numpy().reshape(B, K)[:, 0]
        self.eps = df['eps_sic'].to_numpy().reshape(B, K)[:, 0]          # AP's SIC residual (simulation truth)
        self.beta_tilde = r(10 ** (df['beta_tilde_db'].to_numpy() / 10))
        scale = np.sqrt(self.beta_tilde)[..., None]
        for name in ('y', 'hmis', 'hteach', 'htrue', 'hideal'):
            setattr(self, name + '_n', r(_complex(df, name, N)))           # normalised by sqrt(beta~)
            setattr(self, name, getattr(self, name + '_n') * scale)        # physical scale
        self.unc = r(df['uncertainty'].to_numpy())
        self.t_frac = r(df['t_frac'].to_numpy())
        self._ul_offset_db, self._tau_p = cfg.ul_offset_db, cfg.tau_p
        for pre in ('oracle', 'pseudo'):
            setattr(self, pre + '_cluster', r(df[f'{pre}_cluster'].to_numpy().astype(int)))
            setattr(self, pre + '_rank', r(df[f'{pre}_rank'].to_numpy().astype(int)))
            setattr(self, pre + '_rho', r(df[f'{pre}_rho'].to_numpy()))
        self.features = self._features()

    def _features(self):
        """Per-user AP-side descriptors (eq. 25): despread pilots and the pilot-based LMMSE estimate
        (normalised), log beta~, CSI uncertainty, SNR and the position in the large-scale interval.
        The teacher CSI is NOT an input: it is only the online training target (eqs. 37-39)."""
        snr_p = 10 ** ((self.snr_db + self._ul_offset_db) / 10) * self._tau_p
        y_s = self.y_n * np.sqrt(self.beta_tilde / (self.beta_tilde + 1 / snr_p[:, None]))[..., None]  # y / sqrt(Psi~)
        parts = []
        for v in (y_s, self.hmis_n):
            parts += [v.real, v.imag]
        scal = np.stack([np.log10(self.beta_tilde) / 2, np.log10(self.unc + 1e-6) / 3,
                         np.broadcast_to(self.snr_db[:, None] / 30, (self.B, self.K)), self.t_frac], -1)
        return np.clip(np.concatenate(parts + [scal], -1), -10, 10).astype(np.float32)

    def subset(self, idx):
        new = object.__new__(Blocks)
        for k, v in self.__dict__.items():
            new.__dict__[k] = v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (self.B,) else v
        new.B = len(idx) if not isinstance(idx, slice) else len(range(*idx.indices(self.B)))
        return new


def load(data_dir, cfg):
    d = Path(data_dir)
    src = pd.read_csv(d / 'source.csv.gz')
    tr = pd.read_csv(d / 'target_train.csv.gz')
    te = pd.read_csv(d / 'target_test.csv.gz')
    source = Blocks(src, cfg)
    train = {m: Blocks(g, cfg) for m, g in tr.groupby('ap')}
    test = {(m, s): Blocks(g, cfg) for (m, s), g in te.groupby(['ap', 'snr_db'])}
    return source, train, test
