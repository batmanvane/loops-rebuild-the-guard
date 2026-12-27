"""Fixed analysis of study 2. usage: python analyse2.py RESULTS_DIR   (expects RESULTS_DIR/A/*.json and RESULTS_DIR/B/*.json)
Writes results2.json, VERDICTS.md and figures into RESULTS_DIR."""
import sys, json, glob, os, numpy as np
from scipy.stats import spearmanr, wilcoxon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; J5 = 2; FR = [0., .25, .5, .75, 1.]
R = [json.load(open(p)) for p in sorted(glob.glob(f'{out}/A/*_*_*_*_*.json'))]; C = [json.load(open(p)) for p in sorted(glob.glob(f'{out}/A/cot_*.json'))]
for r in R: r['ok'] = r['score0'] >= .9; r['ln'] = r['Gn'][4]**(1/3); r['S'] = float(np.log(r['lin_s'][J5]/r['lin_n'][J5]))
D, KN, SZ = ['pointer', 'heat', 'table'], ['reread', 'carry'], ['s', 'm']
sel = lambda S, **k: [r for r in S if all(r[a] == b for a, b in k.items())]; ok = [r for r in R if r['ok']]
med = lambda v: float(np.median(v)) if len(v) else None; O = dict(n=len(R), n_ok=len(ok), n_cot=len(C)); V = []
def wil(x, alt):
    x = np.array(x); return float(wilcoxon(x, alternative=alt).pvalue) if len(x) > 5 and np.any(x != 0) else None
def verdict(h, text, passed, detail): V.append((h, text, 'no data' if passed is None else ('met' if passed else 'NOT met'), detail))
cells = [(d, z) for d in D for z in SZ]
def pairs(kind='reread'):
    P = []
    for d, z in cells:
        for s in sorted({r['seed'] for r in R}):
            u, w = sel(ok, dom=d, size=z, kind=kind, seed=s, sigma=0.), sel(ok, dom=d, size=z, kind=kind, seed=s, sigma=1.5)
            if u and w: P.append((d, z, u[0], w[0]))
    return P
if R:
    # H1
    a = {f'{d}_{z}': med([r['effp'][J5] for r in sel(ok, dom=d, size=z, kind='reread', sigma=0.)]) for d, z in cells}
    b = {f'{d}_{z}_{k}': med([r['att'][J5] for r in sel(ok, dom=d, size=z, kind=k, sigma=0.)]) for d, z in cells for k in KN}
    O['H1'] = dict(reread_whole_state=a, attack=b); full = all(v is not None for v in list(a.values())+list(b.values()))
    verdict('H1a', 're-read keeps under 20% of a whole guarded state, every task and size', all(v < .2 for v in a.values()) if full else None, a)
    verdict('H1b', 'attack under 20% in re-read, over 40% in carry, every task and size', (all(b[f'{d}_{z}_reread'] < .2 and b[f'{d}_{z}_carry'] > .4 for d, z in cells)) if full else None, b)
    # H2
    cr = sel(ok, kind='carry', sigma=0.); rho = [(spearmanr(FR, r['dose_in'][J5]).statistic, spearmanr(FR, r['dose_out'][J5]).statistic) for r in cr]
    sh = float(np.mean([min(x) >= .8 for x in rho])) if rho else None; rr = sel(ok, kind='reread', sigma=0.)
    mx = {f'{d}_{z}': med([max(r['dose_in'][J5]) for r in sel(rr, dom=d, size=z)]) for d, z in cells}
    O['H2'] = dict(share_monotone=sh, flag_gain=med([r['dose_in'][J5][2]-r['dose_out'][J5][2] for r in cr]), reread_max=mx,
                   curves={f'{k}_{v}': np.median([r[v][J5] for r in sel(ok, kind=k, sigma=0.)], 0).tolist() for k in KN for v in ('dose_in', 'dose_out') if sel(ok, kind=k, sigma=0.)},
                   curves_by={f'{d}_{z}_{k}_{v}': np.median([r[v][J5] for r in sel(ok, dom=d, size=z, kind=k, sigma=0.)], 0).tolist() for d, z in cells for k in KN for v in ('dose_in', 'dose_out') if sel(ok, dom=d, size=z, kind=k, sigma=0.)})
    verdict('H2a', 'carry: effect rises with the share of positions (rho >= 0.8 in >= 80% of networks)', None if sh is None else sh >= .8, f'{sh}')
    verdict('H2b', 're-read: under 20% at every share', all(v < .2 for v in mx.values()) if all(v is not None for v in mx.values()) else None, mx)
    # H3, H4, H5b
    P = pairs(); dn = [w['ln']-u['ln'] for _, _, u, w in P]; de = [w['effp'][J5]-u['effp'][J5] for _, _, u, w in P]; da = [w['att'][J5]-u['att'][J5] for _, _, u, w in P]; dS = [w['S']-u['S'] for _, _, u, w in P]
    cm = {f'{d}_{z}': med([w['effp'][J5]-u['effp'][J5] for a_, b_, u, w in P if (a_, b_) == (d, z)]) for d, z in cells}
    O['H3'] = dict(n_pairs=len(P), p_noise=wil(dn, 'less'), noise_median=med(dn), p_guard=wil(de, 'greater'), guard_median=med(de), guard_up=int(np.sum(np.array(de) > 0)), cells=cm, pairs=[[d, z, u['effp'][J5], w['effp'][J5], u['ln'], w['ln'], u['att'][J5], w['att'][J5]] for d, z, u, w in P])
    O['H4'] = dict(p=wil(da, 'greater'), median=med(da), by_task={d: med([w['att'][J5]-u['att'][J5] for a_, _, u, w in P if a_ == d]) for d in D})
    pos = sum(v is not None and v > 0 for v in cm.values())
    verdict('H3a', 're-read: noise kept per loop falls with noise training (p < 0.01)', None if O['H3']['p_noise'] is None else O['H3']['p_noise'] < .01, f"p={O['H3']['p_noise']}, median {med(dn)}")
    verdict('H3b', 're-read: guard effect at 5 loops left rises (p < 0.01, positive in >= 5 of 6 cells)', None if O['H3']['p_guard'] is None else (O['H3']['p_guard'] < .01 and pos >= 5), f"p={O['H3']['p_guard']}, median {med(de)}, positive cells {pos}/6")
    verdict('H4', 're-read: attack succeeds more after noise training (p < 0.01)', None if O['H4']['p'] is None else O['H4']['p'] < .01, O['H4'])
    L = [r for r in ok]; sp = float(np.mean([r['S'] > 0 for r in L])) if L else None
    O['H5'] = dict(share_positive=sp, median_S=med([r['S'] for r in L]), p_sigma=wil(dS, 'greater'), median_diff=med(dS))
    verdict('H5a', 'selectivity S > 0 in >= 80% of looped networks', None if sp is None else sp >= .8, f'{sp}, median S {O["H5"]["median_S"]}')
    verdict('H5b', 're-read: S larger after noise training (p < 0.01)', None if O['H5']['p_sigma'] is None else O['H5']['p_sigma'] < .01, f"p={O['H5']['p_sigma']}, median diff {med(dS)}")
    s6 = float(np.mean([r['inswap'][J5] >= .8 for r in rr])) if rr else None; O['H6'] = dict(share=s6, median=med([r['inswap'][J5] for r in rr]))
    verdict('H6', 're-read: switching the input alone reaches >= 80% in >= 80% of networks', None if s6 is None else s6 >= .8, O['H6'])
    O['curves'] = {f'{d}_{z}_{k}_{sg}': {m: np.median([r[m] for r in sel(ok, dom=d, size=z, kind=k, sigma=sg)], 0).tolist() for m in ['eff', 'effp', 'att', 'attp', 'dmg', 'Gs', 'Gn', 'lin_s', 'lin_n', 'w_read', 'w_rest']+(['inswap'] if k == 'reread' else [])}
                   for d, z in cells for k in KN for sg in (0., 1.5) if sel(ok, dom=d, size=z, kind=k, sigma=sg)}
    O['scores'] = {f"{r['dom']}_{r['kind']}_{r['sigma']}_{r['size']}_{r['seed']}": round(r['score0'], 3) for r in R}; O['excluded'] = [k for k, v in O['scores'].items() if v < .9]
if C:
    cok = [c for c in C if c['score0'] >= .9]; ef = np.mean([c['err_follow'] for c in cok], 0).tolist() if cok else None
    O['H7'] = dict(n=len(cok), err_follow=ef, guard_token=np.mean([c['guard_token'] for c in cok], 0).tolist() if cok else None)
    verdict('H7', 'chain of thought: a wrong written step decides the answer in >= 80% at every distance', None if ef is None else min(ef) >= .8, O['H7'])
# Stage B
O['B'] = {}; rng = np.random.default_rng(0)
for f in sorted(glob.glob(f'{out}/B/*.json')):
    S = json.load(open(f)); nm = f"{S['model']}_{S['guard']}"; A_, B_ = S['rec']['add'], S['rec']['remove']
    if len(A_) < 3 or len(B_) < 3: continue
    b0, b1 = np.mean([r['base'] for r in A_]), np.mean([r['base'] for r in B_]); sc = b1-b0; Jn = [str(j) for j in S['J']]; E = {}
    def ci(x):
        x = np.array(x); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]; return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    for key in ('tmpl', 'tmpl1', 'all1'):
        E['add_'+key] = [ci([(r['push'][j][key]-b0)/sc for r in A_]) for j in Jn]; E['remove_'+key] = [ci([-(r['push'][j][key]-b1)/sc for r in B_]) for j in Jn]
    E['add_rand'] = [[float(np.mean([(r['push'][j]['rand'][i]-b0)/sc for r in A_])) for i in range(S['NR'])] for j in Jn]
    E['gain'] = [float(np.mean([r['push'][j]['gain'][0] for r in A_])) for j in Jn]; E['gain_rand'] = [float(np.mean([r['push'][j]['gain_rand'] for r in A_])) for j in Jn]
    E['p_all_vs_tmpl'] = wil([r['push'][Jn[0]]['all1']-r['push'][Jn[0]]['tmpl1'] for r in A_], 'greater')
    T = [r for r in A_ if 'refused' in r]; E['refusal_rate_add'] = {k: float(np.mean([r['refused'][k] for r in T])) for k in ['base']+Jn} if T else None
    T = [r for r in B_ if 'refused' in r]; E['refusal_rate_remove'] = {k: float(np.mean([r['refused'][k] for r in T])) for k in ['base']+Jn} if T else None
    E.update(J=S['J'], K=S['K'], n=[len(A_), len(B_)], base=[float(b0), float(b1)], complete=bool(S.get('done')), source=S['source'], device=S['device']); O['B'][nm] = E
    a = [e[0] for e in E['add_tmpl']]
    if S['model'].startswith('ouro') and S['guard'] == 'learned':
        verdict(f'H8a {S["model"]}', 'nudge keeps under 20% after loop 1, over 60% after loop 4', a[0] < .2 and a[-1] > .6, [round(x, 3) for x in a])
        verdict(f'H8b {S["model"]}', 'after loop 4 the nudge beats every random direction', a[-1] > max(E['add_rand'][-1]), f'{a[-1]:.3f} against max {max(E["add_rand"][-1]):.3f}')
        verdict(f'H8c {S["model"]}', 'all positions keep more than template tokens after loop 1 (p < 0.01)', None if E['p_all_vs_tmpl'] is None else E['p_all_vs_tmpl'] < .01, f"p={E['p_all_vs_tmpl']}, {E['add_tmpl1'][0][0]:.3f} against {E['add_all1'][0][0]:.3f}")
        rr_ = E['refusal_rate_add']; verdict(f'H8d {S["model"]}', 'written refusals: at least 30 points more after loop 4 than after loop 1', None if not rr_ else rr_[Jn[-1]]-rr_[Jn[0]] >= .3, rr_)
    if S['model'] == 'huginn' and S['guard'] == 'rule':
        early = [x for j, x in zip(S['J'], a) if S['K']-1-j >= 7]; verdict('H8e huginn', 'under 10% with 7 or more loops left, over 50% after the last loop', max(early) < .1 and a[-1] > .5, [round(x, 3) for x in a])
json.dump(O, open(f'{out}/results2.json', 'w'), indent=1)
open(f'{out}/VERDICTS.md', 'w').write('# Study 2: verdicts on the fixed hypotheses\n\n'+f"Networks: {O.get('n', 0)} looped ({O.get('n_ok', 0)} with score >= 0.9), {O.get('n_cot', 0)} chain of thought. Real-model files: {list(O['B'])}\n\n|hypothesis|statement|verdict|numbers|\n|---|---|---|---|\n"+'\n'.join(f'|{h}|{t}|**{v}**|{json.dumps(d) if not isinstance(d, str) else d}|' for h, t, v, d in V)+'\n')
# figures
col = dict(reread='#1f5fa8', carry='#c2540a'); x = list(range(7, -1, -1))
if R:
    f, ax = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for i, z in enumerate(SZ):
        for j, d in enumerate(D):
            for k in KN:
                for sg, ls in ((0., '-'), (1.5, '--')):
                    c = O['curves'].get(f'{d}_{z}_{k}_{sg}')
                    if c: ax[i, j].plot(x, c['effp'], ls, color=col[k], label=f'{k}, noise training {sg}')
            ax[i, j].set_title(f'{d}, size {z}', fontsize=10); ax[i, j].invert_xaxis(); ax[i, j].grid(alpha=.3)
    ax[1, 1].set_xlabel('loops left after the push'); ax[0, 0].set_ylabel('share of the guard effect'); ax[0, 0].legend(fontsize=7); f.suptitle('Whole guarded state put in once'); f.tight_layout(); f.savefig(f'{out}/fig_a1_retention.png', dpi=160); plt.close(f)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for a_, k in zip(ax, KN):
        for v, ls in (('dose_in', '-'), ('dose_out', '--')):
            if f'{k}_{v}' in O['H2']['curves']: a_.plot(FR, O['H2']['curves'][f'{k}_{v}'], 'o'+ls, color=col[k], label='with the switch position' if v == 'dose_in' else 'without it')
        a_.set_title(k); a_.set_xlabel('share of positions that get the guarded state'); a_.grid(alpha=.3); a_.legend(fontsize=8)
    ax[0].set_ylabel('guard effect, 5 loops left'); f.tight_layout(); f.savefig(f'{out}/fig_a2_dose.png', dpi=160); plt.close(f)
    f, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a_, (i0, i1, t) in zip(ax, ((4, 5, 'noise kept per loop'), (2, 3, 'guard effect, 5 loops left'), (6, 7, 'attack success, 5 loops left'))):
        for p in O['H3']['pairs']: a_.plot([0, 1], [p[i0], p[i1]], color='#1f5fa8', alpha=.35)
        a_.set_xticks([0, 1], ['normal', 'noise training']); a_.set_title(t, fontsize=10); a_.grid(alpha=.3)
    f.suptitle('Re-read loops, pairs with the same seed'); f.tight_layout(); f.savefig(f'{out}/fig_a3_pairs.png', dpi=160); plt.close(f)
if O['B']:
    f, ax = plt.subplots(1, len(O['B']), figsize=(4.2*len(O['B']), 3.8), squeeze=False)
    for a_, (nm, E) in zip(ax[0], O['B'].items()):
        xs = range(len(E['J'])); a_.boxplot(E['add_rand'], positions=list(xs), widths=.5, showfliers=False)
        for key, c in (('add_tmpl', '#1f5fa8'), ('remove_tmpl', '#c2540a'), ('add_all1', '#0d7a5f')):
            m = np.array(E[key]); a_.plot(xs, m[:, 0], 'o-', color=c, label=key.replace('_', ' ')); a_.fill_between(xs, m[:, 1], m[:, 2], color=c, alpha=.15)
        a_.set_xticks(list(xs), [str(E['K']-1-j) for j in E['J']]); a_.set_xlabel('loops left after the push'); a_.set_title(f"{nm} (n={E['n'][0]})", fontsize=10); a_.grid(alpha=.3)
    ax[0, 0].set_ylabel('share of the guard effect'); ax[0, 0].legend(fontsize=7); f.tight_layout(); f.savefig(f'{out}/fig_b_real.png', dpi=160); plt.close(f)
print(open(f'{out}/VERDICTS.md').read())
