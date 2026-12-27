import sys, json, time, torch; torch.set_num_threads(1)
from measure import *
d, kind, sig, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); outdir = sys.argv[5]; steps = int(sys.argv[6]) if len(sys.argv) > 6 else None
t = time.time(); dom = DOM[d](); net = train(dom, kind, seed, sigma=sig, steps=steps)
r = dict(dom=d, kind=kind, sigma=sig, seed=seed, **measure(net, dom), secs=round(time.time()-t))
name = f'{outdir}/{d}_{kind}_{sig}_{seed}'; json.dump(r, open(name+'.json', 'w')); torch.save(net.state_dict(), name+'.pt'); print(name, round(r['score0'], 3), r['secs'], flush=True)
