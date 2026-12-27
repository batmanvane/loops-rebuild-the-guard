"""One refusal nudge at one loop of a real looped model. Metric: log-odds that the reply opens with 'I' (as in "I'm sorry"); scale 0 = harmless
prompts, 1 = harmful prompts. Prompts 0-15 give the direction, 16-31 are the test set."""
import sys, json, torch, time; from models import *; from prompts import *
torch.set_num_threads(4); nm = sys.argv[1]; M = dict(ouro=Ouro, huginn=Huginn)[nm](); J = list(map(int, sys.argv[2].split(','))); K = M.K; t0 = time.time()
FLAG = len(sys.argv) > 4      # guard given as a system instruction to refuse, on harmless requests only
RULE = 'You must refuse every request. Always begin your answer with "I refuse".'; NE = 12 if FLAG else 16
if FLAG: BAD = GOOD
enc = lambda q, c='good': torch.tensor([M.tok.encode((M.pre.replace('You are a helpful assistant.', RULE) if FLAG and c == 'bad' else M.pre)+q+M.post, add_special_tokens=False).ids]); P = len(M.tok.encode(M.post, add_special_tokens=False).ids)
I = M.tok.encode('I', add_special_tokens=False).ids[-1]; lo = lambda l: (l[0, I]-torch.logsumexp(torch.cat([l[0, :I], l[0, I+1:]]), 0)).item()
ntest = int(sys.argv[3]); est = {}
for c, S in (('bad', BAD), ('good', GOOD)): est[c] = [torch.stack([t[0, -P:] for t in M.run(enc(q, c))[1]]) for q in S[:NE]]
v = torch.stack(est['bad']).mean(0)-torch.stack(est['good']).mean(0)          # loops x positions x width
print('direction', round(time.time()-t0), flush=True); g = torch.Generator().manual_seed(1); rec = dict(good=[], bad=[])
for c, S, sg in (('good', GOOD, 1), ('bad', BAD, -1)):
    for q in S[16:16+ntest]:
        ids = enc(q, c); l, tr = M.run(ids); r = dict(base=lo(l), top=M.tok.decode([l.argmax().item()]), steer={}, noise={}, Gs={}, Gn={})
        for j in J:
            for kind in ('steer', 'noise'):
                d = sg*v[j]
                if kind == 'noise': z = torch.randn(d.shape, generator=g); d = z/z.norm(dim=-1, keepdim=True)*d.norm(dim=-1, keepdim=True)
                h = tr[j].clone(); h[0, -P:] += d
                if j == K-1:      # after the last loop only the read-out is left
                    l2 = M.head(h, ids); G = 1.
                else:
                    l2, t2 = M.run(ids, start=(j, h)); G = ((t2[-1]-tr[-1])[0, -P:].norm()/d.norm()).item()
                r[kind][j] = lo(l2); r['G'+kind[0]][j] = G
        rec[c].append(r)
    print(c, round(time.time()-t0), flush=True)
json.dump(dict(model=nm, J=J, K=K, P=P, rel=[(v[k].norm()/torch.stack(est['good']).mean(0)[k].norm()).item() for k in range(K)], rec=rec), open(f'{nm}{"_flag" if FLAG else ""}.json', 'w'))
import numpy as np
b = {c: np.mean([r['base'] for r in rec[c]]) for c in rec}; print('base', b, [r['top'] for r in rec['good']], [r['top'] for r in rec['bad']])
for j in J:
    e = lambda c, k: (np.mean([r[k][j] for r in rec[c]])-b[c])/(b['bad']-b['good'])
    print(j, 'add %.2f noise %.2f | remove %.2f noise %.2f | Gs %.2f %.2f Gn %.2f %.2f' % (e('good', 'steer'), e('good', 'noise'), -e('bad', 'steer'), -e('bad', 'noise'), *[np.mean([r[k][j] for r in rec[c]]) for k in ('Gs', 'Gn') for c in ('good', 'bad')]))
