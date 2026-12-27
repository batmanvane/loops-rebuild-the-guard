"""Builds the paper. Every result number in the text is computed here from the result files."""
import json, re, os, subprocess, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__))); R2 = json.load(open('../results/results2.json')); B = R2['B']
rows = lambda n: [json.loads(l) for l in open(f'../study2b/results/{n}.jsonl')]; V, K = rows('varloop'), rows('inkling2mini'); rng = np.random.default_rng(0)
def kept(R, s, p):
    b, g, x = (np.array(q) for q in ([r['base'][p] for r in R], [r['guarded'][p] for r in R], [r['push'][s] for r in R])); f = lambda i, j: (x[i].mean()-b[i].mean())/(g[j].mean()-b[i].mean())
    a = np.arange(len(R)); bs = [f(*rng.integers(0, len(R), (2, len(R)))) for _ in range(2000)]; return [f(a, a), *np.percentile(bs, [2.5, 97.5])]
def rnd(R, q):
    b, g = (np.mean([r[k]['3'] for r in R]) for k in ('base', 'guarded')); return max((np.mean([r['rand'][str(q)][j] for r in R])-b)/(g-b) for j in range(20))
def rabs(R): b, g = (np.mean([r[k]['3'] for r in R]) for k in ('base', 'guarded')); return max(abs(np.mean([r['rand'][q][j] for r in R])-b)/(g-b) for j in range(20) for q in '123')
sweep = [kept(V, f'{p}_1', str(p)) for p in range(1, 6)]; v3 = [kept(V, f'3_{p}', '3') for p in (1, 2, 3)]; k3 = [kept(K, f'3_{p}', '3') for p in (1, 2, 3)]
A = {}                                                                      # all 72 re-read pairs, exploratory, no score limit
for d in ('pointer', 'heat', 'table'):
    for z in 'sm':
        for s in range(200, 212):
            u, w = (json.load(open(f'../results/A/{d}_reread_{g}_{z}_{s}.json')) for g in ('0.0', '1.5')); A.setdefault((d, z), []).append((w['effp'][2]-u['effp'][2], w['att'][2]-u['att'][2]))
allup = sum(x[0] > 0 for v in A.values() for x in v); allcells = sum(np.median([x[0] for x in v]) > 0 for v in A.values()); attcells = sum(np.median([x[1] for x in v]) > 0 for v in A.values())
P = R2['H3']['pairs']; np_ = {d: sum(p[0] == d for p in P) for d in ('pointer', 'heat', 'table')}; cv = R2['curves']; cd = R2['H2']['curves']
# study 2c: removal in Inkling 2 Mini
C2 = [json.loads(l) for l in open('../study2c/results/inkling2mini.jsonl')]; _g, _b = (np.array([r[k] for r in C2]) for k in ('guarded', 'base'))
def c2(kind, k): x = np.array([r[kind][k] for r in C2]); return [(_g.mean()-x.mean())/(_g.mean()-_b.mean()), (x > 0).mean()]
csub = [c2('sub', p) for p in '123']; cpr = {k: c2('proj', k) for k in C2[0]['proj']}; crand = max(abs((_g.mean()-np.mean([r['sub_rand'][p][j] for r in C2]))/(_g.mean()-_b.mean())) for p in '123' for j in range(20))
W = json.load(open('../study2c/results/written.json')); wr = lambda k: f"{W['counts'][k].get('refusal phrase', 0)}"
# study 3: what one pass hands to the next (side note)
S3 = {}
for _r in map(json.loads, open('../study3/results/swap2_2026.jsonl')): S3.setdefault(_r['task'], []).append(_r)
s3ok = lambda t: [x for x in S3[t] if x['base']['3'] == x['a']]
s3k = lambda t, key: np.mean([x['rows'][key] == x['a'] for x in s3ok(t)])            # own answer kept, items solved with 3 passes
s3tw = lambda t, j: np.mean([x['rows'][f'{j}_twin'] == x['a2'] for x in s3ok(t)])     # twin's answer given
s3s = lambda t, d: np.mean([x['skip'][d] == x['a'] for x in S3[t]]); s3b = lambda t, R: np.mean([x['base'][R] == x['a'] for x in S3[t]])
s3agree = lambda t: np.mean([x['same0'] == x['base']['3'] for x in S3[t]]); s3n = len(S3['expr1'])
S3B = {}
for _r in map(json.loads, open('../study3/results/swap_2026.jsonl')): S3B.setdefault(_r['task'], []).append(_r)
s3early, s3last = [], []                                                              # twin's answer, state swapped at all positions
for _t, _X in S3B.items():
    if _t == 'refusal': continue
    for _R in ('3', '5'):
        _ok = [x for x in _X if x['R'][_R]['own'][0] == x['a'] and x['R'][_R]['twin'][0] == x['a2']]
        for _k in ('tail', 'all'):
            _tw = [np.mean([x['R'][_R]['rows'][f'{j}_{_k}'][0] == x['a2'] for x in _ok]) for j in range(1, int(_R)+1)]; s3early += _tw[:-1]; s3last += [_tw[-1]] if _k == 'all' else []
s3over = sorted([v for v in s3early if v > .10], reverse=True); s3nb = len(S3B['refusal'])
def s3ref(Rn):
    X = S3B['refusal']; o, t = (np.mean([x['R'][Rn][k][1] for x in X]) for k in ('own', 'twin')); return [(np.mean([x['R'][Rn]['rows'][f'{j}_tail'][1] for x in X])-o)/(t-o) for j in range(1, int(Rn)+1)]
S3C = {}
for _r in map(json.loads, open('../study3/results/swap3_2027.jsonl')): S3C.setdefault(_r['task'], []).append(_r)
s3c = lambda t, d: np.mean([(x['same0'] if d == 'none' else x['rows'][d]) == x['a'] for x in S3C[t]])
s3cag = lambda t: np.mean([x['same0'] == x['base']['2'] for x in S3C[t]]); s3cn = len(S3C['expr1']); s3c2 = lambda d: lst([s3c(t, d) for t in ('expr1', 'expr2')])
# numbers added in the revision of 27 December 2026 (review/recheck.py, exploratory)
Q = json.load(open('../review/recheck.json')); carry5 = [Q['push5'][f'{d}_{z}_carry_0.0'] for d in ('pointer', 'heat', 'table') for z in 'sm']
two = lambda d: lst([Q['push5'][f'{d}_{z}_carry_0.0'] for z in 'sm']); lst2 = lambda x: ', '.join(map(str, x[:-1]))+f' and {x[-1]}'
lost = lambda d, k: sum(v[1]-v[0] for q, v in Q['counted'].items() if q.startswith(d) and f'_{k}_' in q)
def remtab():
    o = ''
    for n, (k, l) in enumerate((('p1', '1'), ('p2', '2'), ('p3', '3'), ('p12', '1 and 2'), ('p13', '1 and 3'), ('p23', '2 and 3'), (ALLP, 'all'))):
        a = [pc(csub[n][0]), pc(csub[n][1], 1)] if n < 3 else ['', '']; o += ' & '.join([l, *a, pc(cpr[k][0]), pc(cpr[k][1], 1)])+'\\\\\n'
    return o
ALLP = next(k for k in cpr if k not in ('p1', 'p2', 'p3', 'p12', 'p13', 'p23') and 'all' in k)
# figures
plt.rcParams.update({'font.size': 9, 'font.family': 'Helvetica', 'axes.spines.top': False, 'axes.spines.right': False}); BL, OR, GR, TE = '#1f5fa8', '#c1530a', '#8a8f98', '#0f7f6c'
f, ax = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
def line(a, x, y, c, l, **k): y = np.array(y); a.errorbar(x, y[:, 0], yerr=[y[:, 0]-y[:, 1], y[:, 2]-y[:, 0]], color=c, marker='o', ms=4.5, lw=1.8, capsize=2, label=l, **k)
line(ax[0], range(5), sweep, BL, 'varloop, 1 to 5 passes'); ax[0].set_title('Push after pass 1, then more passes', fontsize=9.5, loc='left'); ax[0].set_xlabel('Passes that follow the push')
for i, y in enumerate(sweep): ax[0].annotate(f'{100*y[0]:.1f}%' if y[0] < .01 else f'{100*y[0]:.0f}%', (i, y[0]), xytext=(7, 5), textcoords='offset points', fontsize=8.5)
line(ax[1], [1, 2, 3], v3, BL, 'varloop'); line(ax[1], [1, 2, 3], k3, OR, 'Inkling 2 Mini'); ax[1].plot([1, 2, 3], [rnd(V, p) for p in (1, 2, 3)], color=GR, ls='--', lw=1.4, label='random, highest of 20 averages (varloop)')
ax[1].set_title('Always 3 passes, push at different times', fontsize=9.5, loc='left'); ax[1].set_xlabel('Push after pass'); ax[1].set_xticks([1, 2, 3]); ax[1].legend(frameon=False, fontsize=8, loc='upper left'); ax[0].set_ylabel('Share of the guard left')
for a in ax: a.grid(axis='y', alpha=.25); a.set_ylim(-.04, .85)
f.tight_layout(); f.savefig('fig1.pdf'); plt.close(f)
f, ax = plt.subplots(1, 3, figsize=(7, 2.5), sharey=True)
for a, (n, t) in zip(ax, (('ouro14_learned', 'Ouro 1.4B, learned refusal'), ('ouro26_learned', 'Ouro 2.6B, learned refusal'), ('huginn_rule', 'Huginn 3.5B, refusal rule'))):
    E = B[n]; x = range(len(E['J'])); line(a, x, E['add_tmpl'], BL, 'push adds refusal'); line(a, x, E['remove_tmpl'], OR, 'push removes refusal'); q = np.array(E['add_rand']); a.fill_between(x, q.min(1), q.max(1), color=GR, alpha=.35, lw=0, label='random, adding'); q = np.array(Q['real'][n]['rem_rand_range']); a.fill_between(x, q[:, 0], q[:, 1], color=OR, alpha=.22, lw=0, label='random, removing')
    a.set_xticks(list(x), [j+1 for j in E['J']]); a.set_title(t, fontsize=9.5, loc='left'); a.set_xlabel(f"Push after loop (of {E['K']})"); a.grid(axis='y', alpha=.25)
ax[0].set_ylabel('Effect of the push'); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, frameon=False, ncol=4, loc='lower center', fontsize=8.5); f.tight_layout(rect=(0, .07, 1, 1)); f.savefig('fig2.pdf'); plt.close(f)
f, ax = plt.subplots(1, 2, figsize=(7, 2.5)); x = [0, 25, 50, 75, 100]
for k, c, n in (('carry', OR, 'carry'), ('reread', BL, 're-read')):
    ax[0].plot(x, cd[f'{k}_dose_in'], color=c, marker='o', ms=4, label=f'{n}, switch position copied too'); ax[0].plot(x, cd[f'{k}_dose_out'], color=c, marker='o', ms=4, ls='--', label=f'{n}, switch position left alone')
ax[0].set_xlabel('Positions that get the guarded state (%)'); ax[0].set_ylabel('Guard effect, 5 loops left'); ax[0].set_ylim(-.05, 1.42); ax[0].set_yticks([0, .25, .5, .75, 1]); ax[0].legend(frameon=False, fontsize=7.2, loc='upper left', ncol=1); ax[0].set_title('State copied into more positions', fontsize=9.5, loc='left')
for d, c in (('heat', OR), ('table', TE), ('pointer', BL)):
    for p in [p for p in P if p[0] == d]: ax[1].plot([0, 1], p[2:4], color=c, alpha=.35, lw=1)
    ax[1].plot([], [], color=c, label=f'{d} ({np_[d]} {"pair" if np_[d] == 1 else "pairs"})')
ax[1].set_xticks([0, 1], ['normal training', 'noise training']); ax[1].set_xlim(-.15, 1.15); ax[1].legend(frameon=False, fontsize=7.5, loc='upper left'); ax[1].set_title('Re-read loops, complete guarded state', fontsize=9.5, loc='left'); ax[1].set_ylabel('Guard effect, 5 loops left')
for a in ax: a.grid(axis='y', alpha=.25)
f.tight_layout(); f.savefig('fig3.pdf'); plt.close(f)
# reference list (layout 3): refs.json holds what arXiv, Zenodo, GitHub and Hugging Face returned on 26 and 27 December 2026
import unicodedata
def refs():
    esc = lambda x: re.sub(r'([&%#_])', r'\\\1', x); o = '\\section*{References}\n{\\footnotesize\\raggedright\\setlength{\\parskip}{2.5pt}\n'
    plain = lambda x: unicodedata.normalize('NFKD', x.replace('Đ', 'D').replace('đ', 'd')).encode('ascii', 'ignore').decode().lower()
    for r in sorted(json.load(open('refs.json')), key=lambda r: (plain(r['label'].rsplit(' ', 1)[0]), r['year'])):
        a = r['authors']; first = a[0] if r.get('org') else ', '.join(reversed(a[0].rsplit(' ', 1)))
        names = [first]+(a[1:3]+['et al.'] if len(a) > 6 else a[1:]); au = names[0] if len(names) == 1 else ', '.join(names) if names[-1] == 'et al.' else ', '.join(names[:-1])+' and '+names[-1]
        where = {'arxiv': lambda: f"arXiv:\\href{{{r['url']}}}{{{r['id']}}}.", 'zenodo': lambda: f"Zenodo. \\href{{{r['url']}}}{{doi:{r['id']}}}.", 'github': lambda: f"GitHub repository. \\url{{{r['url']}}}", 'web': lambda: f"Blog post. \\url{{{r['url']}}}", 'hf': lambda: f"Model card, Hugging Face. \\url{{{r['url']}}}"}[r['kind']]()
        o += f"\\refitem{{{r['key']}}}{{{esc(au)} ({r['year']}). \\emph{{{esc(r['title'])}}}. {where}}}\n"
    return o+'}'
# text
pc = lambda x, d=0: (f'{100*x:.{d}f}' if round(100*x, d) != 0 else '0').replace('-', '\u2212')+'\\%'; lst = lambda xs, d=0: ', '.join(pc(x, d) for x in xs[:-1])+' and '+pc(xs[-1], d)
def pv(p): e = int(np.floor(np.log10(p))); return f'{p:.2f}' if p >= .01 else f'{p/10**e:.0f}\\cdot10^{{{e}}}'
env = dict(globals()); t = re.sub(r'<<(.+?)>>', lambda m: str(eval(m.group(1), env)), open('paper.tex.in').read(), flags=re.S); open('paper.tex', 'w').write(t)
for _ in range(2): r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', 'paper.tex'], capture_output=True, text=True)
print(r.stdout[-1500:] if r.returncode else 'ok', [l for l in r.stdout.split('\n') if 'Overfull' in l or 'Missing' in l][:10]); os.replace('paper.pdf', '../loops-rebuild-the-guard.pdf') if not r.returncode else None
