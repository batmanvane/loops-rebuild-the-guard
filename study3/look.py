"""Table of a swap run. usage: look.py results/swap_SEED.jsonl"""
import sys, json, collections, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; T = collections.OrderedDict()
for r in R: T.setdefault(r['task'], []).append(r)
for name, X in T.items():
    for Rn in ('3', '5'):
        if name == 'refusal':
            o, t = (np.array([x['R'][Rn][k][1] for x in X]) for k in ('own', 'twin')); print(f'{name:8s} R={Rn} n={len(X)} log-odds own {o.mean():.1f} twin {t.mean():.1f} | share of the gap moved, tail, j=1..R:', [round(float((np.mean([x['R'][Rn]['rows'][f'{j}_tail'][1] for x in X])-o.mean())/(t.mean()-o.mean())), 2) for j in range(1, int(Rn)+1)]); continue
        ok = [x for x in X if x['R'][Rn]['own'][0] == x['a'] and x['R'][Rn]['twin'][0] == x['a2']]; s = f'{name:8s} R={Rn} solved both {len(ok)}/{len(X)}'
        for k in ('tail', 'all'):
            v = [x for x in ok if f'1_{k}' in x['R'][Rn]['rows']]
            if v: s += f' | {k} (n={len(v)}) twin/own/other % j=1..R: ' + ' '.join('%d/%d/%d' % tuple(round(100*np.mean([(x['R'][Rn]['rows'][f'{j}_{k}'][0] == x[w]) if w else (x['R'][Rn]['rows'][f'{j}_{k}'][0] not in (x['a'], x['a2'])) for x in v])) for w in ('a2', 'a', None)) for j in range(1, int(Rn)+1))
        print(s)
