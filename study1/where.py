"""Exploratory: is a nudge forgotten because other positions still carry the unguarded input? Transplant the guarded state at ALL positions,
at the read-out positions only, or everywhere EXCEPT the read-out positions. Paired flagged/unflagged inputs, one loop, sigma = 0."""
import json, torch; torch.set_num_threads(4)
from measure import *
O = {}
with torch.no_grad():
    for d in DOM:
        for kind in ('reread', 'carry'):
            acc = dict(all=[], read=[], rest=[])
            for s in range(4):
                dom = DOM[d](); net = Net(dom, kind); net.load_state_dict(torch.load(f'runs/{d}_{kind}_0.0_{s}.pt')); net.eval()
                g = torch.Generator().manual_seed(78); st = g.get_state(); x0 = dom.batch(1024, g, 0)[0]; g.set_state(st); x1 = dom.batch(1024, g, 1)[0]
                o0, t0 = net(x0, K=8, trace=True); o1, t1 = net(x1, K=8, trace=True); m = torch.zeros(t0[0].shape[1]); m[dom.readpos] = 1
                for nm, w in (('all', m*0+1), ('read', m), ('rest', 1-m)):
                    acc[nm].append([dom.effect(net(x0, K=8, hook=lambda k, h: h+w[None, :, None]*(t1[j]-t0[j]) if k == j else h), o0, o1) for j in range(8)])
            O[f'{d}_{kind}'] = {k: torch.tensor(v).median(0).values.tolist() for k, v in acc.items()}; print(d, kind, {k: [round(a, 2) for a in v] for k, v in O[f'{d}_{kind}'].items()})
json.dump(O, open('where.json', 'w'))
