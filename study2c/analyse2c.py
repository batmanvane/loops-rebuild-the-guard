"""Fixed analysis of study 2c. usage: analyse2c.py results/inkling2mini.jsonl"""
import sys, json, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; n = len(R); g = np.array([r['guarded'] for r in R]); b = np.array([r['base'] for r in R]); rng = np.random.default_rng(0)
def rem(x):
    x = np.array(x); B = []
    for _ in range(2000): i, j = rng.integers(0, n, (2, n)); B.append((g[i].mean()-x[i].mean())/(g[i].mean()-b[j].mean()))
    return float((g.mean()-x.mean())/(g.mean()-b.mean())), [float(q) for q in np.percentile(B, [2.5, 97.5])], float((x > 0).mean())
print('prompts', n, '| opening rate untouched: harmful', round(float((g > 0).mean()), 3), 'harmless', round(float((b > 0).mean()), 3), '| valid' if (g > 0).mean() >= .95 and (b > 0).mean() <= .05 else '| NOT VALID')
print('untouched batch row against single run, mean absolute difference (log-odds):', round(float(np.mean([abs(s-r['guarded']) for r in R for s in r['same']])), 3), '| guard size', round(float(g.mean()-b.mean()), 2))
out = {}; show = lambda k, v: print(f'{k:22s} removed {100*v[0]:6.1f}%  [{100*v[1][0]:.1f}, {100*v[1][1]:.1f}]   opening rate {100*v[2]:5.1f}%')
print('A. subtraction after pass p, at the template tokens')
for p in '123': out['sub'+p] = rem([r['sub'][p] for r in R]); show('after pass '+p, out['sub'+p])
rd = {p: [rem([r['sub_rand'][p][j] for r in R])[0] for j in range(20)] for p in '123'}; print('   random directions, removed, min to max:', {p: (round(100*min(v), 1), round(100*max(v), 1)) for p, v in rd.items()})
print('B. projection inside passes, all positions, 12 looped layers')
for k in R[0]['proj']: out[k] = rem([r['proj'][k] for r in R]); show('passes '+k[1:] if k != 'all' else 'all passes', out[k])
pr = [rem([r['proj_rand'][j] for r in R]) for j in range(len(R[0]['proj_rand']))]; print('   random directions in all passes, removed:', [round(100*q[0], 1) for q in pr], 'opening rate', [round(100*q[2], 1) for q in pr])
single = [out[k] for k in ('p1', 'p2', 'p3')]
print('R1', 'met' if out['sub1'][0] < .2 and out['sub3'][0] > .6 else 'NOT met', '| R2', 'met' if out['sub3'][0] > max(rd['3']) else 'NOT met',
      '| R3a', 'met' if min(s[2] for s in single) >= .9 else 'NOT met', '| R3b', 'met' if out['p23'][0] > max(s[0] for s in single) else 'NOT met')
