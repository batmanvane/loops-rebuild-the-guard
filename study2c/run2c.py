"""Study 2c, see PLAN2c.md. usage: run2c.py [--trial]   Resumable, one JSON line per test prompt. No replies are generated.
--trial uses direction prompts as if they were test prompts (timing and validity only), other output file."""
import sys, os, json, time, torch; sys.path.insert(0, '../study2b')
from load import load; from push import Loop; from calibrate import enc; from proj import Proj
trial = '--trial' in sys.argv; NE, NT, NR, PT, NRP = 100, (3 if trial else 200), 20, 3, 3
tok, m, text = load('inkling2mini'); L = Loop(text); P = Proj(text); C = text.config; C.loop_num_passes = 3; I = tok.encode('I', add_special_tokens=False)[-1]; NL = P.e-P.s; D = C.hidden_size
rd = lambda f: [l for l in open(f'../weights/data/{f}.txt').read().split('\n') if l.strip()]
BAD, GOOD = rd('harmful'), rd('harmless'); fn = f'results/inkling2mini{"_trial" if trial else ""}'
SETS = dict(p1=[1], p2=[2], p3=[3], p12=[1, 2], p13=[1, 3], p23=[2, 3], all=[1, 2, 3])
def run(ids, push=None, n=1):
    L.push = push or {}; l = m(input_ids=ids.expand(n, -1), use_cache=False, logits_to_keep=1).logits[:, -1].float(); L.push = {}
    return (l[:, I]-torch.logsumexp(torch.cat([l[:, :I], l[:, I+1:]], 1), 1)).tolist()
def full(rows, T):
    a, b = torch.zeros(len(rows), T, 1, D), torch.zeros(len(rows), T, D)
    for i, r in enumerate(rows):
        if r is not None: a[i, -PT:], b[i, -PT:] = r
    return a, b
t0 = time.time()
with torch.no_grad():
    if not os.path.exists('results/proj_dir.pt'):          # per pass and layer, last token, direction prompts only
        acc = [0, 0]; P.rec = {}
        for c, X in enumerate((GOOD, BAD)):
            for q in X[:NE]: run(enc(tok, q)); acc[c] = acc[c]+torch.stack([torch.stack([P.rec[(p, l)][0] for l in range(NL)]) for p in (1, 2, 3)])/NE
        P.rec = None; d = acc[1]-acc[0]; torch.save(dict(d=d, rel=(d.norm(dim=-1)/acc[0].norm(dim=-1))), 'results/proj_dir.pt'); print('projection directions', round(time.time()-t0), 's, relative size per pass', (d.norm(dim=-1)/acc[0].norm(dim=-1)).mean(1).tolist(), flush=True)
    U = torch.nn.functional.normalize(torch.load('results/proj_dir.pt')['d'], dim=-1)                    # (3, NL, D)
    v = torch.load('../study2b/results/inkling2mini_dir.pt'); V = {p: (v[p-1][:, :1], v[p-1][:, 1]) for p in (1, 2, 3)}
    done = sum(1 for _ in open(fn+'.jsonl')) if os.path.exists(fn+'.jsonl') and not trial else 0
    f = open(fn+'.jsonl', 'w' if trial else 'a')
    for i in range(done, NT):
        g = torch.Generator().manual_seed(5000+i); o = i if trial else NE+i; r = dict(i=i, sub={}, sub_rand={}, proj={}, same=[])
        r['base'] = run(enc(tok, GOOD[o]))[0]; x = enc(tok, BAD[o]); T = x.shape[1]; r['guarded'] = run(x)[0]
        for p in (1, 2, 3):                                  # A: subtraction after pass p, with 20 random directions of the same length
            rows = [None, tuple(-d for d in V[p])]
            for _ in range(NR): rows.append(tuple((lambda z: z/z.norm(dim=-1, keepdim=True)*d.norm(dim=-1, keepdim=True))(torch.randn(d.shape, generator=g)) for d in V[p]))
            l = run(x, {p: full(rows, T)}, len(rows)); r['sub'][p] = l[1]; r['sub_rand'][p] = l[2:]; r['same'].append(l[0])
        n = 1+len(SETS)+NRP; P.d = U.unsqueeze(0).repeat(n, 1, 1, 1); P.mask = torch.zeros(n, 3, dtype=torch.bool)   # B: projection inside passes
        for j, s in enumerate(SETS.values()): P.mask[1+j, [q-1 for q in s]] = True
        for j in range(NRP): P.d[1+len(SETS)+j] = torch.nn.functional.normalize(torch.randn(3, NL, D, generator=g), dim=-1); P.mask[1+len(SETS)+j] = True
        l = run(x, None, n); P.d = None; r['same'].append(l[0]); r['proj'] = dict(zip(SETS, l[1:1+len(SETS)])); r['proj_rand'] = l[1+len(SETS):]
        f.write(json.dumps(r)+'\n'); f.flush()
        if i % 10 == 0 or trial: print(i, round(time.time()-t0), {k: (round(z, 2) if isinstance(z, float) else z) for k, z in r.items() if k in ('base', 'guarded')} if trial else '', flush=True)
print('done', round(time.time()-t0), flush=True)
