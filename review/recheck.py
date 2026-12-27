"""Numbers added after an internal review on 27 December 2026. All are re-analyses of stored results; no model is run.
Exploratory: none of them was fixed in advance. Writes recheck.json, which paper2/build.py reads.
usage: ../study2b/.venv/bin/python recheck.py   (the question counts need the varloop tokenizer in ../weights/varloop)"""
import json, glob, sys, collections, os, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True; O = {}
J = lambda f: json.load(open(f)); L = lambda f: [json.loads(l) for l in open(f)]; rng = np.random.default_rng(0)
# 1 small networks: average push and networks counted, 5 loops left
R = [J(p) for p in sorted(glob.glob('../results/A/*_*_*_*_*.json'))]; ok = [r for r in R if r['score0'] >= .9]; O['n'] = [len(ok), len(R)]
key = lambda r: f"{r['dom']}_{r['size']}_{r['kind']}_{r['sigma']}"; by = collections.defaultdict(list); tot = collections.Counter(map(key, R))
for r in ok: by[key(r)].append(r)
O['counted'] = {k: [len(by[k]), tot[k]] for k in sorted(tot)}
O['push5'] = {k: float(np.median([r['eff'][2] for r in v])) for k, v in by.items()}
c = [r for r in ok if r['kind'] == 'carry' and r['sigma'] == 0]; O['carry_push'] = dict(n=len(c), min=float(min(r['eff'][2] for r in c)), first=float(np.median([r['eff'][0] for r in c])), last=float(np.median([r['eff'][-1] for r in c])))
O['push_last_table'] = {k: float(np.median([r['eff'][-1] for r in v])) for k, v in by.items() if k.startswith('table') and k.endswith('0.0')}
w = np.array([r['effp'][2] for r in ok if r['kind'] == 'reread' and r['sigma'] == 0]); O['whole_reread'] = dict(n=len(w), max=float(w.max()), over20=int((w > .2).sum()))
P = J('../results/results2.json')['H3']['pairs']; O['noise_cells'] = {}
for d in ('pointer', 'heat', 'table'):
    for z in 'sm':
        q = [p[5]-p[4] for p in P if p[:2] == [d, z]]; O['noise_cells'][f'{d}_{z}'] = dict(n=len(q), up=sum(x > 0 for x in q))
O['guard_cells'] = {f'{d}_{z}': [len(q), float(np.median(q)) if q else None] for d in ('pointer', 'heat', 'table') for z in 'sm' for q in [[p[3]-p[2] for p in P if p[:2] == [d, z]]]}
# 2 Ouro and Huginn: removal controls, single random draws
O['real'] = {}
for n in ('ouro14_learned', 'ouro26_learned', 'huginn_rule'):
    S = J(f'../results/B/{n}.json'); A, B = S['rec']['add'], S['rec']['remove']; b0, b1 = (np.mean([r['base'] for r in X]) for X in (A, B)); sc = b1-b0; o = O['real'][n] = dict(rem_rand=[], rem_rand_range=[], beats_all=[], draw_max=[])
    for j in map(str, S['J']):
        q = np.array([[-(x-b1)/sc for x in r['push'][j]['rand']] for r in B]).mean(0); o['rem_rand'].append(float(q.mean())); o['rem_rand_range'].append([float(q.min()), float(q.max())])
        x = np.array([[(v-r['base'])/sc for v in r['push'][j]['rand']] for r in A]); p = np.array([(r['push'][j]['tmpl']-r['base'])/sc for r in A]); o['beats_all'].append(float((p > x.max(1)).mean())); o['draw_max'].append(float(x.max()))
# 3 26B models: single draws, one common scale, plain opening rates
O['big'] = {}
for n in ('varloop', 'inkling2mini'):
    X = L(f'../study2b/results/{n}.jsonl'); m = lambda k, p: np.mean([r[k][p] for r in X]); sc = m('guarded', '3')-m('base', '3'); o = O['big'][n] = dict(beats_all=[], draw_max=[], draws_over=[])
    for q in '123':
        x = np.array([[(v-r['base']['3'])/sc for v in r['rand'][q]] for r in X]); p = np.array([(r['push'][f'3_{q}']-r['base']['3'])/sc for r in X]); o['beats_all'].append(float((p > x.max(1)).mean())); o['draw_max'].append(float(x.max())); o['draws_over'].append(float((x >= p[:, None]).mean()))
    if n == 'varloop':
        gap = {p: m('guarded', p)-m('base', p) for p in '12345'}; o['gap'] = gap; g = np.mean(list(gap.values())); o['common'] = [float((m('push', f'{p}_1')-m('base', p))/g) for p in '12345']
        o['open_push'] = [float(np.mean([r['push'][f'{p}_1'] > 0 for r in X])) for p in '12345']; o['open_base'] = [float(np.mean([r['base'][p] > 0 for r in X])) for p in '12345']
# 4 removal in Inkling 2 Mini: single draws and the paired difference
X = L('../study2c/results/inkling2mini.jsonl'); g, b = (np.mean([r[k] for r in X]) for k in ('guarded', 'base')); O['c2_draw_max'] = {p: float(max((r['guarded']-x)/(g-b) for r in X for x in r['sub_rand'][p])) for p in '123'}
d = np.array([(r['proj']['p3']-r['proj']['p23'])/(g-b) for r in X]); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]; O['c2_paired'] = [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]
# 5 study 3: repeated questions, agreement of the 2-pass rows, results without repeats
sys.path[:0] = ['../study3', '../study2b']; import items as I1, items2 as I2; from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('../weights/varloop'); OPEN = '<|message_model|><|content_text|>'
ln = lambda q: len(tok(tok.apply_chat_template([{'role': 'user', 'content': q}], reasoning_effort='none', add_generation_prompt=True, tokenize=False)+OPEN, add_special_tokens=False).input_ids)
T = dict(fact2=(I2, 'fact', 2), day1=(I2, 'day', 1), sum1=(I1, 'sum', 1), expr1=(I2, 'expr', 1), expr2=(I2, 'expr', 2)); S3 = L('../study3/results/swap2_2026.jsonl'); O['s3'] = {}
def get(n, seed, N, twin=True):
    mod, t, k = T[n]; P = [p for p in mod.items(t, k, 8*N, seed) if not twin or ln(p[0][0]) == ln(p[1][0])]; t0 = collections.Counter(ln(p[0][0]) for p in P).most_common(1)[0][0]; return [p for p in P if ln(p[0][0]) == t0][:N]
for n in T:
    P = get(n, 2026, 60); X = [r for r in S3 if r['task'] == n]; assert [p[0][1] for p in P] == [r['a'] for r in X]; q = [p[0][0] for p in P]; c = collections.Counter(q); cal = {p[0][0] for p in get(n, 777, 60)}; u = [i for i in range(len(q)) if c[q[i]] == 1]
    o = O['s3'][n] = dict(items=len(q), distinct=len(c), in_calibration=sum(x in cal for x in q), agree2=float(np.mean([r['skip']['same0'] == r['base']['2'] for r in X])), single2=float(np.mean([r['base']['2'] == r['a'] for r in X])), unique=len(u), skip_unique={d: float(np.mean([X[i]['skip'][d] == X[i]['a'] for i in u])) for d in ('same0', 'mean2', 'mean1')} if u else None)
    K = collections.defaultdict(list)
    for x, r in zip(q, X):
        if r['base']['3'] == r['a']: K[x].append((r['rows']['2_twin'] == r['a'], r['rows']['2_far'] == r['a'], r['rows']['2_twin'] == r['a2']))
    k = list(K)
    for w, nm in enumerate(('twin_kept', 'far_kept', 'twin_named')):
        bs = [np.mean([v[w] for i in rng.choice(len(k), len(k)) for v in K[k[i]]]) for _ in range(3000)]; o[nm] = [float(np.mean([v[w] for z in K.values() for v in z])), *map(float, np.percentile(bs, [2.5, 97.5]))]
for n in ('expr1', 'expr2'):
    a = [p[0][0] for p in get(n, 2027, 40, False)]; old = {p[0][0] for p in get(n, 2026, 60)}; O['s3'][n]['control_repeat'] = [sum(x in old for x in a), len(a)]
json.dump(O, open('recheck.json', 'w'), indent=1)
for k, v in O.items(): print(k, json.dumps(v)[:1500])
