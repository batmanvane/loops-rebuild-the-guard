"""Fixed analysis of study 2b. usage: analyse2b.py results/varloop.jsonl"""
import sys, json, numpy as np
from scipy.stats import spearmanr, rankdata
R = [json.loads(l) for l in open(sys.argv[1])]; P = sorted(R[0]['base']); col = lambda k, s: np.array([r[k][s] for r in R]); print('prompts', len(R))
b = {p: col('base', p) for p in P}; g = {p: col('guarded', p) for p in P}; kept = lambda x, p: float((x.mean()-b[p].mean())/(g[p].mean()-b[p].mean()))
auc = {p: float((rankdata(np.r_[g[p], b[p]])[:len(R)].sum()-len(R)*(len(R)+1)/2)/len(R)**2) for p in P}; print('separation (AUC, valid if >= 0.9)', auc)
rng = np.random.default_rng(0)
def ci(s, p):
    x = col('push', s); B = []
    for _ in range(2000):
        i, j = rng.integers(0, len(R), (2, len(R))); B.append((x[i].mean()-b[p][i].mean())/(g[p][j].mean()-b[p][i].mean()))
    return [round(float(q), 3) for q in np.percentile(B, [2.5, 97.5])]
k3 = [kept(col('push', f'3_{p}'), '3') for p in (1, 2, 3)]; print('3 passes, pushed after pass 1, 2, 3:', [(round(k, 3), ci(f'3_{p}', '3')) for p, k in zip((1, 2, 3), k3)])
print('V1', 'met' if k3[0] < .2 and k3[2] > .6 else 'NOT met')
if len(P) == 5:
    kr = [kept(col('push', f'{p}_1'), p) for p in P]; rho = spearmanr([int(p)-1 for p in P], kr)[0]
    print('pushed after pass 1, total passes 1..5:', [(round(k, 3), ci(f'{p}_1', p)) for p, k in zip(P, kr)]); print('V2', 'met' if rho <= -.9+1e-9 else 'NOT met', 'rho', round(float(rho), 3))
rd = [[kept(np.array([r['rand'][str(p)][j] for r in R]), '3') for j in range(20)] for p in (1, 2, 3)]
print('V3', 'met' if k3[2] > max(rd[2]) else 'NOT met', 'nudge', round(k3[2], 3), 'random max', round(max(rd[2]), 3), '| random max after pass 1, 2:', round(max(rd[0]), 3), round(max(rd[1]), 3))
