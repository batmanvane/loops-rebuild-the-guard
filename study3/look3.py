"""Table for swap3.py (exploratory). usage: look3.py results/swap3_SEED.jsonl"""
import sys, json, collections, numpy as np
rng = np.random.default_rng(0); T = collections.OrderedDict()
for r in map(json.loads, open(sys.argv[1])): T.setdefault(r['task'], []).append(r)
def ci(v): v = np.array(v, float); return '[%+d, %+d]' % tuple(np.round(100*np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], [2.5, 97.5])))
for name, X in T.items():
    u = np.array([x['same0'] == x['a'] for x in X], float)
    print(f"{name} n={len(X)} correct with 1, 2, 3 passes: " + ' '.join('%d%%' % round(100*np.mean([x['base'][R] == x['a'] for x in X])) for R in '123') + f" | untouched row agrees with the single 2-pass run {round(100*np.mean([x['same0'] == x['base']['2'] for x in X]))}% | untouched 2-pass row correct {round(100*u.mean())}%")
    for d in X[0]['rows']:
        v = np.array([x['rows'][d] == x['a'] for x in X], float); print(f"   {d:11s} correct {round(100*v.mean()):3d}%   gain over untouched {ci(v-u)}")
