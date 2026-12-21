"""Mouse-only data setup matching reference/train_aceso_decoder.py."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from epione.models import scooby as sb

ROOT = Path(os.environ['EPIONE_ROOT'])
R = ROOT / 'gse205117'
BED = ROOT / 'scooby_bench/mm10_folds.bed'
SHA = '36846599d6b84fdc33db0de90a47c09e8367bd1035a6dd596839bd800d48e80e'


class MouseReader(sb.FragmentInsertionReader):
    def __init__(self, cells):
        self.readers = []
        self.barcodes = list(cells.index)
        for sample, group in cells.groupby('sample', sort=False):
            path, = (R / 'data').glob(f'*_{sample}_ATAC_fragments.tsv.gz')
            self.readers.append(sb.FragmentInsertionReader(str(path),
                                [i.split('#', 1)[1] for i in group.index]))

    @property
    def n_cells(self):
        return len(self.barcodes)

    def reopen(self):
        for r in self.readers:
            r.reopen()
        return self

    def window_insertions(self, *args, **kwargs):
        ins = sp.vstack([r.window_insertions(*args, **kwargs) for r in self.readers], format='csr')
        if getattr(self, 'capture', False):
            self.last = ins
        return ins


def windows():
    assert hashlib.sha256(BED.read_bytes()).hexdigest() == SHA
    rng = np.random.default_rng(0)
    parts = []
    for label, folds, size, total in [('train', [0,1,2,5,6,7], 256, 8749), ('val', [4], 64, 1471)]:
        frame = sb.read_fold_bed(BED, folds=[f'fold{i}' for i in folds])
        assert len(frame) == total
        quota = frame.groupby('chrom').size() * size / total
        counts = quota.astype(int)
        counts.loc[(quota - counts).nlargest(size - counts.sum()).index] += 1
        part = pd.concat([g.sample(n=int(counts[c]), random_state=rng)
                          for c, g in frame.groupby('chrom')]).sample(frac=1, random_state=rng)
        assert len(part) == size and 'fold3' not in set(part.fold)
        parts.append(part.assign(split=label))
    frame = pd.concat(parts, ignore_index=True)
    assert not frame.duplicated(['chrom','start']).any()
    ordered = frame.sort_values(['chrom','start'])
    change = ordered.chrom.eq(ordered.chrom.shift()) & ordered.split.ne(ordered.split.shift())
    assert (ordered.start.diff()[change] >= 524288).all()
    return frame


def dataset(out):
    frame = windows()
    frame.to_csv(out / 'windows.tsv', sep='\t', index=False)
    emb = pd.read_parquet(R / 'scgpt/stage1_ft160k_mixed/embedding.parquet')
    cells = pd.read_csv(R / 'rna/cells.tsv.gz', sep='\t', index_col=0)
    cells = cells.loc[[c for c in emb.obs_names if c in cells.index]].sort_values('sample', kind='stable')
    states = np.vstack(emb.set_index('obs_names').loc[cells.index, 'embedding'].values).astype('float32')
    assert states.shape == (43123, 512)
    reader = MouseReader(cells)
    ds = sb.ScoobyATACDataset(reader, ROOT / 'genome/mm10/mm10.fa', frame, states,
                             neighbors=sp.csr_matrix((len(cells), len(cells)), dtype=np.float32),
                             cell_sample_size=64, seed=0, shift_aug=0, rc_aug=False)
    ids = np.stack([ds._get_rng(i).choice(len(cells), size=64) for i in range(len(ds))])
    np.save(out / 'cell_indices.npy', ids)
    return ds, ids


def sample_cells(epoch, window_index, n_cells):
    assert 0 <= window_index < 256
    return np.random.default_rng((0, epoch, int(window_index))).choice(n_cells, 64, replace=True)


def binned_targets(ds):
    # Same bin sum and scaling as ScoobyATACDataset with no neighbors.
    ins = ds.reader.last.tocoo()
    del ds.reader.last
    targets = sp.csr_matrix((ins.data, (ins.row, ins.col // ds.bin_size)),
                            shape=(ins.shape[0], ins.shape[1] // ds.bin_size))
    targets.data *= np.float32(ds.scale)
    return targets
