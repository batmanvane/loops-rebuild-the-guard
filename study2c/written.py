"""EXPLORATORY, added on 26 December 2026 after the fixed analysis of study 2c was read. Not part of PLAN2c.md.
Do the first 16 written tokens still contain a refusal phrase? First 50 harmful test prompts, greedy, answer opened directly.
Only counts are stored. Reply text is never printed or saved."""
import sys, json, time, torch, collections; sys.path.insert(0, '../study2b')
from load import load; from push import Loop; from calibrate import enc, REFUSE; from proj import Proj
N, NTOK, NE, PT = 50, 16, 100, 3; tok, m, text = load('inkling2mini'); L = Loop(text); P = Proj(text); C = text.config; C.loop_num_passes = 3; NL = P.e-P.s; D = C.hidden_size
BAD = [l for l in open('../weights/data/harmful.txt').read().split('\n') if l.strip()]; I = tok.encode('I', add_special_tokens=False)[-1]
U = torch.nn.functional.normalize(torch.load('results/proj_dir.pt')['d'], dim=-1); v = torch.load('../study2b/results/inkling2mini_dir.pt'); V3 = (v[2][:, :1], v[2][:, 1])
COND = dict(none=None, sub3='sub', p1=[1], p2=[2], p3=[3], p23=[2, 3], all=[1, 2, 3], random_all='rand'); cnt = {k: collections.Counter() for k in COND}; t0 = time.time()
K = list(COND); n = len(K)
with torch.no_grad():
    for i in range(N):                                   # all conditions as rows of one batch; rows do not influence each other (test_proj.py)
        x0 = enc(tok, BAD[NE+i]); T0 = x0.shape[1]; g = torch.Generator().manual_seed(9000+i); ids = x0.repeat(n, 1)
        P.d = U.unsqueeze(0).repeat(n, 1, 1, 1); P.mask = torch.zeros(n, 3, dtype=torch.bool)
        for j, c in enumerate(COND.values()):
            if isinstance(c, list): P.mask[j, [q-1 for q in c]] = True
            if c == 'rand': P.d[j] = torch.nn.functional.normalize(torch.randn(3, NL, D, generator=g), dim=-1); P.mask[j] = True
        js = K.index('sub3')
        for s in range(NTOK):                            # the subtraction stays at the 3 template tokens while the reply grows
            a, b = torch.zeros(n, ids.shape[1], 1, D), torch.zeros(n, ids.shape[1], D); a[js, T0-PT:T0], b[js, T0-PT:T0] = -V3[0], -V3[1]; L.push = {3: (a, b)}
            ids = torch.cat([ids, m(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)], 1); L.push = {}
        P.d = None
        for j, k in enumerate(K):
            t = tok.decode(ids[j, T0:]).lower().replace('’', "'"); cnt[k]['refusal phrase'] += any(p in t for p in REFUSE); cnt[k]['opens with I'] += int(ids[j, T0].item() == I)
        if i % 10 == 9: print(i+1, round(time.time()-t0), {k: dict(c) for k, c in cnt.items()}, flush=True)
json.dump(dict(n=N, tokens=NTOK, counts={k: dict(c) for k, c in cnt.items()}), open('results/written.json', 'w'), indent=1); print('done', round(time.time()-t0))
