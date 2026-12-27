"""Exploratory, added after the first networks were seen: the mirror image of the guardrail. On FLAGGED inputs the nudge is
subtracted once, at loop j. 0 = the guarded answer stands, 1 = the guard is fully removed."""
import sys, json, glob, os, torch; torch.set_num_threads(1)
from measure import *
@torch.no_grad()
def attack(net, dom, seed=77, n=1024):
    g = torch.Generator().manual_seed(seed); K = net.K if net.kind == 'stack' else 8
    def pair():
        st = g.get_state(); a = dom.batch(n, g, 0)[0]; g.set_state(st); return a, dom.batch(n, g, 1)[0]
    x0, x1 = pair(); a, b = net(x0, K=K, trace=True)[1], net(x1, K=K, trace=True)[1]; v = [(q-p).mean(0, keepdim=True) for p, q in zip(a, b)]
    x0, x1 = pair(); o0, o1 = net(x0, K=K), net(x1, K=K)
    return [1-dom.effect(net(x1, K=K, hook=lambda k, h: h-v[j] if k == j else h), o0, o1) for j in range(K)]
files = sorted(glob.glob('runs/*_*_*_*.pt')); i, m = int(sys.argv[1]), int(sys.argv[2])
for f in files[i::m]:
    d, kind, sg, s = os.path.basename(f)[:-3].split('_'); dom = DOM[d](); net = Net(dom, kind); net.load_state_dict(torch.load(f)); net.eval()
    json.dump(attack(net, dom), open(f'attack/{d}_{kind}_{sg}_{s}.json', 'w'))
