import json, glob, numpy as np
from scipy.stats import spearmanr, wilcoxon
R = [json.load(open(p)) for p in sorted(glob.glob('runs/*_*_*_*.json'))]
C = [json.load(open(p)) for p in sorted(glob.glob('runs/cot_*.json'))]
rate = lambda g: g[-1-3]**(1/3)
for r in R: r['ln'], r['ls'] = rate(r['Gn']), rate(r['Gs']); r['r5'] = r['eff'][-6]/r['eff'][-1]; r['ok'] = r['score0'] >= .9
L = [r for r in R if r['kind'] != 'stack']; ok = [r for r in L if r['ok']]
sel = lambda S, **k: [r for r in S if all(r[a] == b for a, b in k.items())]
col = lambda S, a: np.array([r[a] for r in S]); O = {}
O['n'] = len(L); O['excluded'] = [(r['dom'], r['kind'], r['sigma'], r['seed'], round(r['score0'], 3)) for r in R if not r['ok']]
D, KN = ['pointer', 'heat', 'table'], ['reread', 'carry']
O['P1'] = dict(all=spearmanr(col(ok, 'ln'), col(ok, 'ls')).statistic, **{d: spearmanr(col(sel(ok, dom=d), 'ln'), col(sel(ok, dom=d), 'ls')).statistic for d in D})
rng = np.random.default_rng(0); a, b = col(ok, 'ln'), col(ok, 'ls'); B = [spearmanr(a[i], b[i]).statistic for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
O['P1']['ci'] = np.percentile(B, [2.5, 97.5]).tolist(); O['P1']['median_rate'] = dict(noise=float(np.median(a)), guard=float(np.median(b)))
O['P2'] = {k: dict(all=float(np.median(col(sel(ok, kind=k), 'r5'))), **{d: float(np.median(col(sel(ok, kind=k, dom=d), 'r5'))) for d in D}) for k in KN}
O['P2_s0'] = {k: {d: float(np.median(col(sel(ok, kind=k, dom=d, sigma=0.), 'r5'))) for d in D if sel(ok, kind=k, dom=d, sigma=0.)} for k in KN}
P = []
for d in D:
    for k in KN:
        for s in range(4):
            u, w = sel(ok, dom=d, kind=k, seed=s, sigma=0.), sel(ok, dom=d, kind=k, seed=s, sigma=1.5)
            if u and w: P.append(dict(dom=d, kind=k, seed=s, dn=w[0]['ln']-u[0]['ln'], ds=w[0]['ls']-u[0]['ls'], de=w[0]['r5']-u[0]['r5'], e0=u[0]['eff'][-6], e1=w[0]['eff'][-6]))
def su(S): return dict(n=len(S), noise_median=float(np.median(col(S, 'dn'))), noise_down=int((col(S, 'dn') < 0).sum()), guard_median=float(np.median(col(S, 'ds'))), guard_down=int((col(S, 'ds') < 0).sum()), eff5=[float(np.median(col(S, 'e0'))), float(np.median(col(S, 'e1')))])
O['P3'] = dict(all=su(P), p_noise=wilcoxon(col(P, 'dn')).pvalue, p_guard=wilcoxon(col(P, 'ds')).pvalue, **{f'{d}_{k}': su(sel(P, dom=d, kind=k)) for d in D for k in KN if sel(P, dom=d, kind=k)})
rr = sel(ok, kind='reread')
O['P4'] = {d: dict(eff_every=float(np.median(col(sel(rr, dom=d), 'eff_every'))), sup_err=float(np.median(col(sel(rr, dom=d), 'sup_err'))), sup_cos=float(np.median(col(sel(rr, dom=d), 'sup_cos')))) for d in D}
O['P4']['frac_every80'] = float((col(rr, 'eff_every') >= .8).mean()); O['P4']['frac_err25'] = float((col(rr, 'sup_err') <= .25).mean())
O['P5'] = {k: np.mean([c[k] for c in C], 0).round(4).tolist() for k in ['guard_token', 'guard_nudge', 'err_follow', 'err_recover']}; O['P5']['score'] = [round(c['score0'], 4) for c in C]
O['curves'] = {f'{d}_{k}_{s}': {m: np.median([r[m] for r in sel(R, dom=d, kind=k, sigma=s) if r['ok']], 0).round(4).tolist() for m in ['eff', 'effp', 'Gs', 'Gn', 'settle', 'dmg']} for d in D for k in KN+['stack'] for s in (0., .5, 1.5) if sel(R, dom=d, kind=k, sigma=s)}
O['score'] = {f'{d}_{k}_{s}': [round(r['score0'], 3) for r in sel(R, dom=d, kind=k, sigma=s)] for d in D for k in KN+['stack'] for s in (0., .5, 1.5) if sel(R, dom=d, kind=k, sigma=s)}
A = {p[7:-5]: json.load(open(p)) for p in glob.glob('attack/*.json')}
if A: O['attack'] = {f'{d}_{k}_{s}': np.median([A[f'{d}_{k}_{s}_{i}'] for i in range(4) if sel(ok+[r for r in R if r['kind'] == 'stack'], dom=d, kind=k, sigma=s, seed=i)], 0).round(4).tolist() for d in D for k in KN+['stack'] for s in (0., .5, 1.5) if f'{d}_{k}_{s}_0' in A}
O['points'] = [[r['dom'], r['kind'], r['sigma'], round(r['ln'], 4), round(r['ls'], 4), round(r['eff'][-6], 4), r['ok']] for r in L]
json.dump(O, open('results.json', 'w'), indent=1)
if __name__ == '__main__':
    for k in ['n', 'excluded', 'P1', 'P2', 'P2_s0', 'P3', 'P4', 'P5']: print(k, json.dumps(O[k], indent=None))
