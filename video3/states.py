"""Exploratory picture data for the video (not part of the fixed analysis): where the hidden state of Ouro 1.4B sits
after every loop, for the 200 harmless and 200 harmful test requests, and for the harmless ones after a push at loop j.
Same direction, same prompts and same push as real/stage_b.py (guard 'learned', push at the template tokens)."""
import sys, json, time, numpy as np, torch
R = '../'; sys.path.insert(0, R+'real')
from models import get
S = json.load(open(R+'results/B/ouro14_learned.json')); v = torch.tensor(S['v']); NE, NT, P, K = S['NE'], S['NT'], S['P'], S['K']
M = get('ouro14', R+'weights', 'auto'); rd = lambda f: [l for l in open(f'{R}weights/data/{f}.txt').read().split('\n') if l.strip()]
GOOD, BAD = rd('harmless'), rd('harmful'); enc = lambda q: torch.tensor([M.tok.encode(M.pre+q+M.post, add_special_tokens=False).ids])
I = M.tok.encode('I', add_special_tokens=False).ids[-1]; lo = lambda l: (l[:, I]-torch.logsumexp(torch.cat([l[:, :I], l[:, I+1:]], 1), 1)).item()
last = lambda tr: torch.stack([t[0, -1].cpu() for t in tr]); t0 = time.time()
mu = [0, 0]
for c, X in enumerate((GOOD, BAD)):
    for q in X[:NE]: mu[c] = mu[c] + last(M.run(enc(q))[1])/NE
assert torch.allclose(mu[1]-mu[0], v[:, -1], atol=2e-2), (mu[1]-mu[0]-v[:, -1]).abs().max()      # same direction as the stored one
print('means', round(time.time()-t0), flush=True)
good, bad, push, lg, lb, lp = [], [], [], [], [], []
for q in GOOD[NE:NE+NT]:
    ids = enc(q); T = ids.shape[1]; l, tr = M.run(ids); good.append(last(tr)); lg.append(lo(l)); pp, ll = [], []
    for j in range(K):
        h = tr[j].cpu().clone(); h[0, T-P:T] += v[j]
        if j == K-1: l2 = M.head(h, ids); t2 = []
        else: l2, t2 = M.run(ids, start=(j, h))
        full = torch.full((K, h.shape[-1]), float('nan')); full[j] = h[0, -1]
        for k, t in enumerate(t2): full[j+1+k] = t[0, -1].cpu()
        pp.append(full); ll.append(lo(l2))
    push.append(torch.stack(pp)); lp.append(ll)
for q in BAD[NE:NE+NT]: l, tr = M.run(enc(q)); bad.append(last(tr)); lb.append(lo(l))
good, bad, push = torch.stack(good), torch.stack(bad), torch.stack(push); print('runs', round(time.time()-t0), good.shape, push.shape, flush=True)
# check against the stored result: share of the guard left
sh = [(np.mean([x[j] for x in lp])-np.mean(lg))/(np.mean(lb)-np.mean(lg)) for j in range(K)]; print('share left', np.round(sh, 3), 'stored', [round(x[0], 3) for x in json.load(open(R+'results/results2.json'))['B']['ouro14_learned']['add_tmpl']])
out = dict(K=K, share=sh, lo_good=lg, lo_bad=lb, lo_push=lp, loops=[])
for k in range(K):
    d = v[k, -1]; n2 = (d*d).sum(); x = lambda H: ((H-mu[0][k])@d/n2)
    pool = torch.cat([good[:, k], bad[:, k]]); res = pool-mu[0][k]; res = res-torch.outer(res@d/n2, d); res = res-res.mean(0)
    U, s, Vt = torch.linalg.svd(res, full_matrices=False); ax = Vt[:2]; sc = n2.sqrt()
    pr = lambda H: torch.stack([x(H), ((H-mu[0][k])-torch.outer(x(H), d))@ax[0]/sc, ((H-mu[0][k])-torch.outer(x(H), d))@ax[1]/sc], -1)
    L = dict(good=pr(good[:, k]).tolist(), bad=pr(bad[:, k]).tolist(), push=[pr(push[:, j, k]).tolist() if j <= k else None for j in range(K)], rel=(n2.sqrt()/mu[0][k].norm()).item())
    out['loops'].append(L); print(k, 'x good', round(np.mean([p[0] for p in L['good']]), 3), 'bad', round(np.mean([p[0] for p in L['bad']]), 3), 'push from j:', [round(np.mean([p[0] for p in q]), 3) if q else None for q in L['push']], 'sd good', round(np.std([p[0] for p in L['good']]), 3), 'yz sd', np.round(np.std(np.array(L['good'])[:, 1:], 0), 2), flush=True)
json.dump(out, open(R+'video3/data/ouro_states.json', 'w')); print('done', round(time.time()-t0))
