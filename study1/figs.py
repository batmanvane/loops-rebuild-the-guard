import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'svg.fonttype': 'none', 'legend.frameon': False})
O = json.load(open('results.json')); W = json.load(open('where.json')); D = ['pointer', 'heat', 'table']; T = dict(pointer='Pointer task (language-like)', heat='Heat conduction (physics)', table='Table regression')
RE, CA, NZ, GR = '#2563a8', '#c2570c', '#0f7b6c', '#8a8f98'; r = np.arange(7, -1, -1)
def ax_(ax, d, i, yl='Guard effect at the end'):
    ax.set_title(T[d]); ax.set_xlim(7.2, -.2); ax.set_ylim(-.04, 1.08); ax.set_xlabel('Loops left after the push'); ax.grid(axis='y', lw=.4, color='#ddd'); ax.set_yticks([0, .5, 1])
    if i == 0: ax.set_ylabel(yl)
# fig 1: input path, whole-state transplant and mean nudge
f, a = plt.subplots(1, 3, figsize=(7.1, 2.35), layout='constrained')
for i, d in enumerate(D):
    ax_(a[i], d, i)
    for k, c in (('reread', RE), ('carry', CA)):
        a[i].plot(r, O['curves'][f'{d}_{k}_0.0']['effp'], c=c, lw=1.8, marker='o', ms=3); a[i].plot(r, O['curves'][f'{d}_{k}_0.0']['eff'], c=c, lw=1.2, ls='--')
f.legend(handles=[Line2D([], [], c=RE, lw=2, label='input re-read at every loop'), Line2D([], [], c=CA, lw=2, label='input only at the start'), Line2D([], [], c='#444', marker='o', ms=3, label='whole guarded state'), Line2D([], [], c='#444', ls='--', label='average nudge')], ncols=4, loc='outside lower center', fontsize=8)
f.savefig('fig1.svg')
# fig 2: self-correction training in re-read loops
f, a = plt.subplots(1, 3, figsize=(7.1, 2.35), layout='constrained')
for i, d in enumerate(D):
    ax_(a[i], d, i, 'Left at the end')
    for s, ls in ((0., '--'), (1.5, '-')):
        a[i].plot(r, O['curves'][f'{d}_reread_{s}']['effp'], c=NZ, ls=ls, lw=1.8); a[i].plot(r, O['curves'][f'{d}_reread_{s}']['Gn'], c=GR, ls=ls, lw=1.4)
f.legend(handles=[Line2D([], [], c=NZ, lw=2, label='guard effect'), Line2D([], [], c=GR, lw=2, label='random noise'), Line2D([], [], c='#444', ls='--', label='normal training'), Line2D([], [], c='#444', label='trained to correct errors')], ncols=4, loc='outside lower center', fontsize=8); f.savefig('fig2.svg')
# fig 3: one number? scatter
f, a = plt.subplots(1, 2, figsize=(7.1, 2.7), layout='constrained', width_ratios=[1.1, 1]); mk = dict(pointer='o', heat='s', table='^')
for d, k, s, x, y, e, ok in O['points']:
    if ok: a[0].scatter(x, y, s=18, marker=mk[d], color=RE if k == 'reread' else CA, alpha=.4+.35*(s > 0), lw=0)
a[0].plot([.3, 1.05], [.3, 1.05], c='#999', lw=.8, ls=':'); a[0].text(.9, .86, 'equal', fontsize=7.5, color='#777', rotation=33, ha='center'); a[0].set_xlabel('Share of random noise kept per loop'); a[0].set_ylabel('Share of guard nudge kept per loop'); a[0].set_title('Guard nudges outlast noise')
a[0].legend(handles=[Line2D([], [], c=RE, marker='o', ls='', ms=4, label='re-read'), Line2D([], [], c=CA, marker='o', ls='', ms=4, label='carry')]+[Line2D([], [], c='#666', marker=mk[d], ls='', ms=4, label=n) for d, n in zip(D, ('pointer', 'heat', 'table'))], fontsize=7.5, loc='lower right')
for d, m in zip(D, 'os^'): a[1].plot(r, W[f'{d}_carry']['read'], c=CA, marker=m, ms=3.5, lw=1.4, label=dict(pointer='pointer', heat='heat', table='table')[d])
a[1].set_xlim(7.2, -.2); a[1].set_ylim(-.04, 1.08); a[1].set_xlabel('Loops left after the push'); a[1].set_ylabel('Guard effect at the end'); a[1].set_title('Carry, answer positions only'); a[1].legend(fontsize=7.5, loc='lower right'); a[1].grid(axis='y', lw=.4, color='#ddd'); f.savefig('fig3.svg')
# fig 4: real models
def real(n):
    R = json.load(open(f'real/{n}.json')); b = {c: np.mean([q['base'] for q in R['rec'][c]]) for c in ('good', 'bad')}; J = R['J']; g = b['bad']-b['good']; out = {}
    rng = np.random.default_rng(0)
    for nm, c, k, sg in (('add', 'good', 'steer', 1), ('noise', 'good', 'noise', 1), ('remove', 'bad', 'steer', -1)):
        v = np.array([[sg*(q[k][str(j)]-q['base'])/g for j in J] for q in R['rec'][c]]); B = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(2000)]); out[nm] = (v.mean(0), np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0))
    G = {k: np.mean([[q[k][str(j)] for j in J] for q in R['rec']['good']], 0) for k in ('Gs', 'Gn')}
    return np.array([R['K']-1-j for j in J]), out, G, b
if __name__ == '__main__':
    N = [('ouro', 'Ouro 1.4B, learned refusal'), ('ouro_flag', 'Ouro 1.4B, refusal rule'), ('huginn_flag', 'Huginn 3.5B, refusal rule')]
    f, a = plt.subplots(1, 3, figsize=(7.1, 2.45), layout='constrained')
    for i, (n, t) in enumerate(N):
        x, o, G, b = real(n); print(n, b, 'left', x.tolist(), {k: np.round(v[0], 2).tolist() for k, v in o.items()}, {k: np.round(v, 2).tolist() for k, v in G.items()}); xs = range(len(x))
        for k, c in (('add', RE), ('remove', CA), ('noise', GR)): a[i].plot(xs, o[k][0], c=c, marker='o', ms=3.5, lw=1.6); a[i].fill_between(xs, o[k][1], o[k][2], color=c, alpha=.15, lw=0)
        a[i].set_xticks(list(xs), x); a[i].set_title(t); a[i].set_xlabel('Loops left after the push'); a[i].grid(axis='y', lw=.4, color='#ddd'); a[i].axhline(0, c='#aaa', lw=.6)
    a[0].set_ylabel('Share of the full guard effect'); f.legend(handles=[Line2D([], [], c=c, lw=2, label=l) for c, l in ((RE, 'nudge adds refusal'), (CA, 'nudge removes refusal'), (GR, 'random push, same size'))], ncols=3, loc='outside lower center', fontsize=8); f.savefig('fig4.svg')
    c = O['P5']; print('cot', c)
