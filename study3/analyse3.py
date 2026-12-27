"""Fixed analysis of study 3. usage: analyse3.py results/swap2_2026.jsonl results/swap_2026.jsonl"""
import sys, json, collections, numpy as np
rng = np.random.default_rng(0); pc = lambda v: ' n/a' if v != v else '%3d%%' % round(100*v)
def group(f):
    T = collections.OrderedDict()
    for r in map(json.loads, open(f)): T.setdefault(r['task'], []).append(r)
    return T
def ci(v):
    v = np.array(v, float)
    if not len(v): return '[n/a]'
    return '[%d, %d]' % tuple(np.round(100*np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], [2.5, 97.5])))
A = group(sys.argv[1]); V = {}; keep = {}; DON = ['twin', 'far', 'mean', 'stall', 'zero']
print('== swap2: 3 passes, whole state replaced after pass 1 or 2 ==')
for name, X in A.items():
    ok = [x for x in X if x['base']['3'] == x['a']]; print(f"{name:6s} n={len(X)} correct with 1, 2, 3 passes: " + ' '.join(pc(np.mean([x['base'][R] == x['a'] for x in X])) for R in '123') + f" | solved {len(ok)}{'' if len(ok) >= 20 else ' NOT INTERPRETABLE'} | untouched row agrees {pc(np.mean([x['same0'] == x['base']['3'] for x in X]))}")
    for j in '12':
        k = {d: np.mean([x['rows'][f'{j}_{d}'] == x['a'] for x in ok]) for d in DON}; keep[name, j] = k; tw = np.mean([x['rows'][f'{j}_twin'] == x['a2'] for x in ok]); keep[name, j]['twin_answer'] = tw
        print(f'   after pass {j}: own answer kept ' + ' | '.join(f"{d} {pc(k[d])} {ci([x['rows'][f'{j}_{d}'] == x['a'] for x in ok])}" for d in DON) + f' || twin answer {pc(tw)}')
    s = {d: np.mean([x['skip'][d] == x['a'] for x in X]) for d in ('same0', 'mean2', 'own2', 'mean1')}; keep[name, 'skip'] = s
    print('   2 passes in total, correct: untouched ' + pc(s['same0']) + ' | mean2 ' + pc(s['mean2']) + ' ' + ci([(x['skip']['mean2'] == x['a'])-(x['skip']['same0'] == x['a']) for x in X]) + ' (interval of the gain) | own2 ' + pc(s['own2']) + ' | mean1 ' + pc(s['mean1']))
T = list(A); multi = [t for t in ('expr1', 'expr2') if t in A]
V['S1'] = all(keep[t, j][d] >= .85 for t in T for j in '12' for d in ('twin', 'mean')) and all(keep[t, j]['twin_answer'] <= .10 for t in T for j in '12') and all(keep[t, '1']['far'] >= .85 for t in T)
V['S2'] = all(keep[t, '2']['mean']-keep[t, '2']['stall'] >= .30 for t in multi) and keep['sum1', '2']['stall'] >= .85
V['S3'] = all(keep[t, j][d] >= .90 for t in ('fact2', 'day1') for j in '12' for d in ('twin', 'far', 'mean', 'stall') if not (j == '1' and d == 'stall'))
V['S4'] = all(keep[t, 'skip']['mean2']-keep[t, 'skip']['same0'] >= .20 and keep[t, 'skip']['mean1']-keep[t, 'skip']['same0'] < .10 for t in multi)
if len(sys.argv) > 2:
    B = group(sys.argv[2]); print('== swap: twin state after pass j, 3 and 5 passes =='); s5 = True
    for name, X in B.items():
        for Rn in ('3', '5'):
            if name == 'refusal':
                o, t = (np.array([x['R'][Rn][k][1] for x in X]) for k in ('own', 'twin')); m = [float((np.mean([x['R'][Rn]['rows'][f'{j}_tail'][1] for x in X])-o.mean())/(t.mean()-o.mean())) for j in range(1, int(Rn)+1)]
                print(f'{name:8s} {Rn} passes n={len(X)} share of the gap moved by the tail swap after pass 1..{Rn}: ' + ' '.join(pc(v) for v in m)); s5 &= max(m[:-1]) < .35 and m[-1] > .60; continue
            ok = [x for x in X if x['R'][Rn]['own'][0] == x['a'] and x['R'][Rn]['twin'][0] == x['a2']]; line = f"{name:8s} {Rn} passes solved both {len(ok)}/{len(X)}{'' if len(ok) >= 20 else ' NOT INTERPRETABLE'}"
            for k in ('tail', 'all'):
                tw = [np.mean([x['R'][Rn]['rows'][f'{j}_{k}'][0] == x['a2'] for x in ok]) for j in range(1, int(Rn)+1)]; ow = [np.mean([x['R'][Rn]['rows'][f'{j}_{k}'][0] == x['a'] for x in ok]) for j in range(1, int(Rn)+1)]
                line += f' | {k}: twin answer after pass 1..{Rn} ' + ' '.join(pc(v) for v in tw) + ' (own ' + ' '.join(pc(v) for v in ow) + ')'
                if len(ok) >= 20: s5 &= max(tw[:-1]) <= .10 and (k == 'tail' or tw[-1] > max(tw[:-1]))
            print(line)
    V['S5'] = bool(s5)
print(' | '.join(f"{k} {'met' if v else 'NOT met'}" for k, v in V.items()))
