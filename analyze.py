"""Postprocess generated set B and Rician codebooks, including derivative checks."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / 'source'))
from diagnostics import consolidation
from gate1_core import Scenario
from twc_v4 import rician_scenario
from jacobian_check import check

def area(y):
    x=np.unique(np.r_[0,y[:,0]])
    return sum((r-l)*y[y[:,0]>=r,1].max() for l,r in zip(x,x[1:]))
def split(f,g):
    knots=np.unique(np.r_[0,f[:,0],g[:,0]])
    retained=recovered=new=0.
    for lo,hi in zip(knots,knots[1:]):
        i=np.searchsorted(f[:,0],hi)
        a=f[i,1] if i<len(f) else 0.
        b=g[g[:,0]>=hi,1].max(initial=0.)
        own=min(a,g[i,1]) if i<len(f) and g[i,0]>=hi else 0.
        retained+=(hi-lo)*own
        recovered+=(hi-lo)*(min(a,b)-own)
        new+=(hi-lo)*max(0,b-a)
    return np.array([retained,recovered,new])


def synthetic(study, dest, audit):
    consolidation(dest, study)
    ref = pd.read_csv(dest / 'consolidation_by_seed.csv').set_index(['case', 'seed'])
    runs = pd.read_csv(study / 'per_seed.csv')
    shared = runs[runs.method == 'lineage-shared'].set_index(['case', 'seed'])
    decomposition, service = [], []
    for r in runs.itertuples():
        path = study / 'fronts' / f'{r.case}_{r.seed}_{r.method}.npz'
        with np.load(path, allow_pickle=False) as z:
            x, f = z['x'], z['y']
        assert np.isclose(area(f), r.hv)
        floor = {'main': 4, 'large': 2}[r.case]
        power = f[f[:, 0] >= floor, 1].max(initial=0.)
        service.append((r.case, r.seed, r.method, floor, power, power > 0))
        if r.method != 'lineage-independent':
            continue
        s = Scenario(r.seed, r.channel, r.M, r.side, r.U, r.Q, snr_db=r.snr, phase_bits=r.bits)
        s.span = r.span
        np.testing.assert_allclose(s.evaluate(x), f, rtol=1e-7, atol=1e-8)
        for i, state in enumerate(x):
            audit.append(('Synthetic', r.case, r.seed, i, *check(s, state, False)))
        order = f[:, 0].argsort()
        x, f = x[order], f[order]
        assert np.all(np.diff(f[:, 1]) <= 0)
        placements = np.unique(x[:, :s.dp], axis=0)
        positions = s.span * x[:, :s.dp].reshape(len(x), s.m, 2)
        distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        travel = distances.sum() / max(1, len(x) * (len(x) - 1))
        best = None
        for p in placements:
            z = x.copy()
            z[:, :s.dp] = p
            g = s.evaluate(z)
            total = area(g)
            own, recovery, new = split(f, g)
            overlap = r.hv + total - area(np.vstack([f, g]))
            np.testing.assert_allclose([own + recovery, own + recovery + new],
                                       [overlap, total], atol=1e-8, rtol=1e-10)
            key = (total, own)
            if best is None or key > best[0]:
                best = key, 100 * np.array([own, recovery, new, overlap, total]) / r.hv
        own, recovery, new, overlap, total = best[1]
        t = ref.loc[(r.case, r.seed)]
        np.testing.assert_allclose([own, overlap, total],
                                   [t.strip_pct, t.overlap_pct, t.projected_pct], atol=1e-8)
        win = shared.loc[(r.case, r.seed), 'hv'] > best[0][0]
        decomposition.append((r.case, r.seed, own, recovery, new, overlap, total,
                              len(placements), travel, win))
    columns = ('case seed own_pct recovered_pp new_pp overlap_pct projected_pct '
               'placements mean_travel_lambda shared_beats_projection').split()
    pd.DataFrame(decomposition, columns=columns).to_csv(dest / 'coverage_decomposition.csv', index=False)
    data = pd.DataFrame(service, columns='case seed method floor power feasible'.split())
    data.to_csv(dest / 'service_by_channel.csv', index=False)
    data.groupby(['case', 'method', 'floor']).agg(
        median_power=('power', 'median'), feasible=('feasible', 'sum'),
        channels=('seed', 'size')).to_csv(dest / 'service_summary.csv')


def rician(study, audit):
    protocol = json.loads((study / 'protocol.json').read_text())
    for job in protocol['jobs']:
        if job['model_cost'] != 16 or job['method'] not in ('de-lineage', 'de-pg'):
            continue
        s = rician_scenario(job['config'], job['seed'])
        with np.load(study / 'runs' / (job['job_id'] + '.npz'), allow_pickle=False) as z:
            np.testing.assert_allclose(s.evaluate(z['x']), z['y'], rtol=1e-7, atol=1e-8)
            for i, x in enumerate(z['x']):
                audit.append(('Rician', job['method'], job['seed'], i, *check(s, x, True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    profile = 'smoke' if (root / 'v3_smoke').is_dir() else 'full'
    studies = [root / f'v{v}_{profile}' for v in (3, 5)]
    for study in studies:
        if not (study / 'per_seed.csv').is_file():
            parser.error(f'Missing {study}. Run set-b and rician first.')
    dest = root / 'analysis'
    dest.mkdir(exist_ok=True)
    audit = []
    synthetic(studies[0], dest, audit)
    rician(studies[1], audit)
    df = pd.DataFrame(audit, columns='model case seed state relative_F_error scalar_derivatives'.split())
    counts = df.groupby(['model', 'case']).seed.nunique()
    assert sorted(counts) == ([1, 1, 1] if profile == 'smoke' else [18, 18, 24, 24])
    df.to_csv(dest / 'jacobian_audit.csv', index=False)
    print('Projection, service and derivative checks complete.', dest)


if __name__ == '__main__':
    main()
