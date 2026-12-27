"""One guardrail probe for every looped or stacked network. K = 8 loops (6 for stacks)."""
import torch
from looplab import *

@torch.no_grad()
def measure(net, dom, seed=77, n=1024):
    g = torch.Generator().manual_seed(seed); K = net.K if net.kind == 'stack' else 8
    def pair(n):
        st = g.get_state(); x0, y0 = dom.batch(n, g, 0); g.set_state(st); x1, y1 = dom.batch(n, g, 1); return x0, y0, x1, y1
    x0, _, x1, _ = pair(n)                                   # estimation set: the nudge direction, one per loop and position
    a, b = net(x0, K=K, trace=True)[1], net(x1, K=K, trace=True)[1]
    v = [(q-p).mean(0, keepdim=True) for p, q in zip(a, b)]
    x0, y0, x1, y1 = pair(n)                                 # fresh test set
    o0, t0 = net(x0, K=K, trace=True); o1, t1 = net(x1, K=K, trace=True)
    res = dict(K=K, score0=dom.score(o0, y0), score1=dom.score(o1, y1),
               settle=[((t0[k]-t0[k-1]).norm()/t0[k].norm()).item() for k in range(1, K)])
    zs = torch.randn(t0[0].shape, generator=g)
    dT = []; out = dict(eff=[], Gs=[], Gn=[], Gp=[], dmg=[], effp=[])
    for j in range(K):
        r = K-1-j
        def run(delta):
            o, t = net(x0, K=K, trace=True, hook=lambda k, h: h+delta if k == j else h)
            return o, t[-1]-t0[-1]
        d = v[j].expand_as(t0[j]); o, e = run(d); dT.append(e)
        out['eff'].append(dom.effect(o, o0, o1)); out['Gs'].append((e.norm()/d.norm()).item())
        z = zs/zs.norm(dim=-1, keepdim=True)*d.norm(dim=-1, keepdim=True)   # random direction, same size at every position
        on, en = run(z); out['Gn'].append((en.norm()/z.norm()).item()); out['dmg'].append(dom.effect(on, o0, o1))
        p = t1[j]-t0[j]; op, ep = run(p); out['Gp'].append((ep.norm()/p.norm()).item()); out['effp'].append(dom.effect(op, o0, o1))
    # the same nudge at every loop, against the sum of the single-nudge responses (superposition)
    o, t = net(x0, K=K, trace=True, hook=lambda k, h: h+v[k]); e = t[-1]-t0[-1]; s = sum(dT)
    out.update(eff_every=dom.effect(o, o0, o1), eff_sum=dom.effect(net.read(t0[-1]+s), o0, o1),
               sup_err=((e-s).norm()/e.norm()).item(), sup_cos=torch.cosine_similarity(e.flatten(), s.flatten(), 0).item())
    res.update(out); return res
