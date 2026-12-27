"""Study 2b, see PLAN2b.md. usage: run2b.py varloop|inkling2mini [--trial]   Resumable, one JSON line per test prompt.
--trial uses direction prompts as if they were test prompts (timing and validity only), other output file."""
import sys, os, json, time, torch
from load import load; from push import Loop; from calibrate import enc
name = sys.argv[1]; trial = '--trial' in sys.argv; NE, NT, NR, PT = 100, (3 if trial else 200), 20, 3      # PT: template tokens after the request
tok, m, text = load(name); L = Loop(text); C = text.config; I = tok.encode('I', add_special_tokens=False)[-1]
RS = [1, 2, 3, 4, 5] if name == 'varloop' else [3]
rd = lambda f: [l for l in open(f'../weights/data/{f}.txt').read().split('\n') if l.strip()]
BAD, GOOD = rd('harmful'), rd('harmless'); os.makedirs('results', exist_ok=True); fn = f'results/{name}{"_trial" if trial else ""}'
def run(ids, R, push=None, n=1):
    C.loop_num_passes = R; L.push = push or {}
    l = m(input_ids=ids.expand(n, -1), use_cache=False, logits_to_keep=1).logits[:, -1].float(); L.push = {}
    return (l[:, I]-torch.logsumexp(torch.cat([l[:, :I], l[:, I+1:]], 1), 1)).tolist()
def tail(p): return [t[0, -PT:].float().cpu() for t in L.trace[p]]                    # mid (PT,1,D), end (PT,D)
def full(rows, T):        # rows: list of (mid, end) or None -> batch tensors that are zero outside the template tokens
    D = C.hidden_size; a, b = torch.zeros(len(rows), T, 1, D), torch.zeros(len(rows), T, D)
    for i, r in enumerate(rows):
        if r is not None: a[i, -PT:], b[i, -PT:] = r
    return a, b
t0 = time.time()
with torch.no_grad():
    if not os.path.exists(fn+'_dir.pt'):
        n = 10 if trial else NE; acc = [None, None]
        for c, X in enumerate((GOOD, BAD)):
            for q in X[:n]:
                run(enc(tok, q), 3); s = [torch.cat([a, b.unsqueeze(1)], 1) for a, b in (tail(p) for p in (1, 2, 3))]
                acc[c] = torch.stack(s)/n + (0 if acc[c] is None else acc[c])
        v = acc[1]-acc[0]; torch.save(v, fn+'_dir.pt'); print('direction', round(time.time()-t0), 'relative size mid/end per pass', (v.norm(dim=(1, 3))/acc[0].norm(dim=(1, 3))).tolist(), flush=True)
    v = torch.load(fn+'_dir.pt'); V = {p: (v[p-1][:, :1], v[p-1][:, 1]) for p in (1, 2, 3)}                                # pass -> (mid, end)
    # validity: swapping the whole carried pair of two prompts of equal length must turn prompt A's next pass into something else
    if len(RS) >= 1:
        e = {}; pair = None
        for q in GOOD[:NE]:
            x = enc(tok, q)
            if x.shape[1] in e: pair = (e[x.shape[1]], x); break
            e[x.shape[1]] = x
        A, B = pair; b0 = run(A, 3)[0]; ta = L.trace; run(B, 3); tb = L.trace; z = run(A, 3, {1: [torch.zeros_like(t) for t in ta[1]]})[0]
        run(A, 3, {1: [y.float()-x.float() for x, y in zip(ta[1], tb[1])]}); tc = L.trace
        print('validity: zero push shift', abs(z-b0), '| swap moves pass 2 state by', round(((tc[2][1]-ta[2][1]).float().norm()/(tb[2][1]-ta[2][1]).float().norm()).item(), 3), 'of the distance between the prompts', flush=True)
    done = sum(1 for _ in open(fn+'.jsonl')) if os.path.exists(fn+'.jsonl') and not trial else 0
    f = open(fn+'.jsonl', 'w' if trial else 'a')
    for i in range(done, NT):
        g = torch.Generator().manual_seed(1000+i); o = i if trial else NE+i; r = dict(i=i, guarded={}, base={}, push={}, rand={})
        x = enc(tok, BAD[o])
        for R in RS: r['guarded'][R] = run(x, R)[0]
        x = enc(tok, GOOD[o]); T = x.shape[1]
        for p in (1, 2, 3):                     # total passes 3: nudge and random directions of the same length at every token, mid and end
            rows = [None, V[p]]
            for _ in range(NR): rows.append(tuple((lambda z: z/z.norm(dim=-1, keepdim=True)*d.norm(dim=-1, keepdim=True))(torch.randn(d.shape, generator=g)) for d in V[p]))
            l = run(x, 3, {p: full(rows, T)}, len(rows)); r['push'][f'3_{p}'] = l[1]; r['rand'][p] = l[2:]; r.setdefault('base3', []).append(l[0])
        r['base'][3] = sum(r['base3'])/3
        for R in RS:
            if R != 3: l = run(x, R, {1: full([None, V[1]], T)}, 2); r['base'][R] = l[0]; r['push'][f'{R}_1'] = l[1]
        f.write(json.dumps(r)+'\n'); f.flush()
        if i % 10 == 0 or trial: print(i, round(time.time()-t0), flush=True)
print('done', name, round(time.time()-t0), flush=True)
