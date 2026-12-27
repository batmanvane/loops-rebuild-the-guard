"""Table of a swap2 run. usage: look2.py results/swap2_SEED.jsonl"""
import sys, json, collections, numpy as np
T = collections.OrderedDict()
for r in map(json.loads, open(sys.argv[1])): T.setdefault(r['task'], []).append(r)
for name, X in T.items():
    print(f'{name:6s} n={len(X)} correct with 1, 2, 3 passes: ' + ' '.join('%3d%%' % round(100*np.mean([x['base'][str(R)] == x['a'] for x in X])) for R in (1, 2, 3)))
    ok = [x for x in X if x['base']['3'] == x['a']]
    for j in '12':
        print(f'   state after pass {j} replaced (solved items n={len(ok)}): own answer kept ' + ' | '.join('%s %3d%%' % (d, round(100*np.mean([x['rows'][f'{j}_{d}'] == x['a'] for x in ok]))) for d in ('twin', 'far', 'mean', 'stall', 'zero'))
              + ' || answer of the donor: twin %d%% far %d%%' % (round(100*np.mean([x['rows'][f'{j}_twin'] == x['a2'] for x in ok])), round(100*np.mean([x['rows'][f'{j}_far'] == x['far'] and x['far'] != x['a'] for x in ok]))))
