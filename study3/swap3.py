"""Exploratory follow-up to S4 of PLAN3.md, written on 26 December 2026 AFTER the test result of study 3 was seen. Not part of the fixed plan.
Question: is the state that lets a 2-pass run answer like a 3-pass run specific to the task, or a general "late pass" state?
2 passes in total. The carried state after pass 1 (all positions unless noted) is replaced, in expr1 and expr2 (fresh items):
  mean2_same  average state after pass 2 over the other problems of the same task (repeats S4)
  mean1_same  the same after pass 1 (control without progress)
  mean2_day, mean2_fact  average state after pass 2 of another task (day1, fact2); the donor is longer, so its first P positions
              (shared start of the prompt) and its last T-P positions are used
  mean1_day   the same after pass 1 (control)
  shift_same  own state plus (mean after pass 2 minus mean after pass 1) of the same task: one constant shift
  shift_day   own state plus that shift taken from day1
  last3_same  mean2_same at the last 3 positions only
Expectation written before the run: mean2_same repeats (gain of at least 20 points over the untouched 2-pass run). The states of another
task help less than mean2_same and more than mean1_same. No expectation for the shifts and for last3.
usage: swap3.py SEED N     No replies are generated."""
import sys, json, time, torch, collections; sys.path.insert(0, '../study2b')
from load import load; from push import Loop; from calibrate import enc
import items as I1, items2 as I2
SEED, N = int(sys.argv[1]), int(sys.argv[2]); tok, m, text = load('varloop'); L = Loop(text); C = text.config; tid = lambda s: tok.encode(s, add_special_tokens=False)[0]
def logits(ids, Rn, push=None, n=1):
    C.loop_num_passes = Rn; L.push = push or {}; l = m(input_ids=ids.expand(n, -1), use_cache=False, logits_to_keep=1).logits[:, -1].float(); L.push = {}; return l.cpu()
cpu = lambda tr: {p: tuple(t[0].float().cpu() for t in v) for p, v in tr.items()}
def one_length(mod, t, k, n):
    P = mod.items(t, k, 8*n, SEED); T0 = collections.Counter(enc(tok, p[0][0]).shape[1] for p in P).most_common(1)[0][0]
    return [p for p in P if enc(tok, p[0][0]).shape[1] == T0][:n], T0
t0 = time.time(); out = open(f'results/swap3_{SEED}.jsonl', 'a'); DONOR = {}
with torch.no_grad():
    for name, (t, k) in dict(day=('day', 1), fact=('fact', 2)).items():
        P, Td = one_length(I2, t, k, N); TR = []
        for p in P: logits(enc(tok, p[0][0]), 3); TR.append(cpu(L.trace))
        DONOR[name] = dict(ids=enc(tok, P[0][0][0])[0].tolist(), T=Td, mean={j: tuple(torch.stack([tr[j][z] for tr in TR]).mean(0) for z in (0, 1)) for j in (1, 2)})
        print('donor', name, len(P), 'tokens', Td, round(time.time()-t0), flush=True)
    for name, k in (('expr1', 1), ('expr2', 2)):
        P, T0 = one_length(I2, 'expr', k, N); X = [enc(tok, p[0][0]) for p in P]; ic = [tid(c) for c in P[0][2]]; pick = lambda l: P[0][2][int(l[ic].argmax())]; base = []; TR = []
        for p, x in zip(P, X): base.append({Rn: pick(logits(x, Rn)[0]) for Rn in (1, 2, 3)}); TR.append(cpu(L.trace))
        own = X[0][0].tolist(); al = {}
        for d, D in DONOR.items():
            assert D['T'] >= T0, (d, D['T'], T0); pre = next(i for i, (a, b) in enumerate(zip(own, D['ids'])) if a != b)
            al[d] = lambda v, pre=pre, D=D: torch.cat([v[:pre], v[D['T']-(T0-pre):]]); print(name, 'tokens', T0, 'donor', d, 'shared start', pre, flush=True)
        for i, (p, x) in enumerate(zip(P, X)):
            oth = [q for q in range(len(P)) if q != i]; mean = lambda j, z: torch.stack([TR[q][j][z] for q in oth]).mean(0); o = TR[i][1]
            def last3(z):
                v = torch.zeros_like(o[z]); v[-3:] = (mean(2, z)-o[z])[-3:]; return v
            rows = dict(mean2_same=lambda z: mean(2, z)-o[z], mean1_same=lambda z: mean(1, z)-o[z],
                        mean2_day=lambda z: al['day'](DONOR['day']['mean'][2][z])-o[z], mean2_fact=lambda z: al['fact'](DONOR['fact']['mean'][2][z])-o[z],
                        mean1_day=lambda z: al['day'](DONOR['day']['mean'][1][z])-o[z], shift_same=lambda z: mean(2, z)-mean(1, z),
                        shift_day=lambda z: al['day'](DONOR['day']['mean'][2][z]-DONOR['day']['mean'][1][z]), last3_same=last3)
            a_, b_ = torch.zeros(1+len(rows), *o[0].shape), torch.zeros(1+len(rows), *o[1].shape)
            for w, d in enumerate(rows): a_[1+w], b_[1+w] = rows[d](0), rows[d](1)
            l = logits(x, 2, {1: (a_, b_)}, 1+len(rows))
            out.write(json.dumps(dict(task=name, i=i, a=p[0][1], base=base[i], same0=pick(l[0]), rows={d: pick(l[1+w]) for w, d in enumerate(rows)}))+'\n'); out.flush()
        print(name, 'done', len(P), round(time.time()-t0), flush=True)
