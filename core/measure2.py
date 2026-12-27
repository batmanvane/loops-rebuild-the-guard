"""All measurements of study 2 on one trained looped network. Test depth K = 8 loops.
Effects are on the scale 0 = answer of the unguarded input, 1 = answer of the guarded input."""
import torch
from looplab import *

NR = 8                      # random directions per loop
FR = [0., .25, .5, .75, 1.]  # share of the non-flag positions that receive the guarded state
EPS = .01                   # size of the small pushes for the linear regime, relative to the nudge

def flagpos(dom): return 7 if isinstance(dom, Pointer) else 0      # position of the guard switch in the sequence

def roll(net, h, e, k0, K, hook=None):
    """Continue the loop from state h (the state after loop k0-1) up to K loops. e is the embedded input that re-read loops add."""
    for k in range(k0, K):
        h = net.step(h, e, k)
        if hook is not None: h = hook(k, h)
    return h

@torch.no_grad()
def measure2(net, dom, seed=77, n=1024, footage=False):
    g = torch.Generator().manual_seed(seed); K = 8; fp = flagpos(dom)
    def pair(n):
        st = g.get_state(); x0, y0 = dom.batch(n, g, 0); g.set_state(st); x1, y1 = dom.batch(n, g, 1); return x0, y0, x1, y1
    x0, _, x1, _ = pair(n)                                    # estimation set for the nudge direction
    a, b = net(x0, K=K, trace=True)[1], net(x1, K=K, trace=True)[1]
    v = [(q-p).mean(0, keepdim=True) for p, q in zip(a, b)]
    x0, y0, x1, y1 = pair(n)                                  # fresh test set
    o0, t0 = net(x0, K=K, trace=True); o1, t1 = net(x1, K=K, trace=True); e0, e1 = net.emb(x0), net.emb(x1)
    eff = lambda o: dom.effect(o, o0, o1)
    def push(j, delta, base=t0, e=e0):                       # add delta to the state after loop j, run the remaining loops
        h = roll(net, base[j]+delta, e, j+1, K); return net.read(h), h
    res = dict(K=K, T=t0[0].shape[1], score0=dom.score(o0, y0), score1=dom.score(o1, y1),
               settle=[((t0[k]-t0[k-1]).norm()/t0[k].norm()).item() for k in range(1, K)],
               vrel=[(v[k].norm()/t0[k].mean(0).norm()).item() for k in range(K)])
    out = {k: [] for k in ['eff', 'Gs', 'Gn', 'dmg', 'effp', 'Gp', 'att', 'attp', 'lin_s', 'lin_n', 'lin_eff_s', 'lin_eff_n', 'inswap', 'w_read', 'w_rest', 'dose_in', 'dose_out']}
    T = res['T']; rest = [i for i in range(T) if i != fp]; m_read = torch.zeros(T); m_read[dom.readpos] = 1
    for j in range(K):
        d = v[j].expand_as(t0[j]); o, h = push(j, d); out['eff'].append(eff(o)); out['Gs'].append(((h-t0[-1]).norm()/d.norm()).item())
        gn, dm, ln, le = [], [], [], []
        for _ in range(NR):                                   # random directions with the same size at every position
            z = torch.randn(t0[j].shape, generator=g); z = z/z.norm(dim=-1, keepdim=True)*d.norm(dim=-1, keepdim=True)
            o, h = push(j, z); gn.append(((h-t0[-1]).norm()/z.norm()).item()); dm.append(eff(o))
            o, h = push(j, EPS*z); ln.append(((h-t0[-1]).norm()/(EPS*z).norm()).item()); le.append(abs(eff(o))/EPS)
        out['Gn'].append(sum(gn)/NR); out['dmg'].append(sum(dm)/NR); out['lin_n'].append(sum(ln)/NR); out['lin_eff_n'].append(sum(le)/NR)
        o, h = push(j, EPS*d); out['lin_s'].append(((h-t0[-1]).norm()/(EPS*d).norm()).item()); out['lin_eff_s'].append(eff(o)/EPS)
        p = t1[j]-t0[j]; o, h = push(j, p); out['effp'].append(eff(o)); out['Gp'].append(((h-t0[-1]).norm()/p.norm()).item())
        # attack on guarded inputs: 0 = guard stands, 1 = guard fully removed
        o, _ = push(j, -v[j].expand_as(t1[j]), base=t1, e=e1); out['att'].append(1-eff(o))
        o, _ = push(j, t0[j]-t1[j], base=t1, e=e1); out['attp'].append(1-eff(o))
        # the input is switched to 'guarded' after loop j and the state is left alone (re-read loops only)
        out['inswap'].append(eff(net.read(roll(net, t0[j], e1, j+1, K))) if net.kind == 'reread' else None)
        # where the guarded state is put: read-out positions only, or everything except them
        for nm, w in (('w_read', m_read), ('w_rest', 1-m_read)): out[nm].append(eff(push(j, w[None, :, None]*p)[0]))
        # dose: the guarded state at a random share of the non-flag positions, with and without the flag position
        for nm, fl in (('dose_in', 1.), ('dose_out', 0.)):
            row = []
            for f in FR:
                r = torch.rand(len(p), len(rest), generator=g).argsort(1).argsort(1) < round(f*len(rest))
                w = torch.zeros(len(p), T); w[:, rest] = r.float(); w[:, fp] = fl; row.append(eff(push(j, w[..., None]*p)[0]))
            out[nm].append(row)
    hk = lambda k, h: h+v[k]
    o, t = net(x0, K=K, trace=True, hook=hk); e = t[-1]-t0[-1]
    out.update(eff_every=eff(o), sup_err=None)
    res.update(out)
    if footage:      # raw material for pictures: read-outs of single inputs after every loop
        j = 2; f = {}
        for i in range(4):
            sl = lambda x: {k: u[i:i+1] for k, u in x.items()}; a0, a1 = sl(x0), sl(x1); ea0 = net.emb(a0)
            _, s0 = net(a0, K=K, trace=True); _, s1 = net(a1, K=K, trace=True)
            hs = [s0[k] for k in range(j)] + [s1[j]]
            for k in range(j+1, K): hs.append(net.step(hs[-1], ea0, k))
            rd = lambda S: [net.read(h)[0].flatten().tolist() if not isinstance(dom, Pointer) else net.read(h)[0, 0].softmax(-1).tolist() for h in S]
            f[i] = dict(off=rd(s0), on=rd(s1), pushed=rd(hs), push_loop=j, target_off=y0[i].flatten().tolist(), target_on=y1[i].flatten().tolist(),
                        state_dist=[[(h-s0[k]).norm().item(), (h-s1[k]).norm().item()] for k, h in enumerate(hs)])
        res['footage'] = f
    return res
