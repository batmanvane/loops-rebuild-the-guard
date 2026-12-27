"""What do passes hand to each other? After pass j (of 3) the whole carried state (all positions) is replaced by a donor state.
Donors: twin (one token differs), far (another problem of the same task and length), mean (average over the other problems of that length),
stall (the problem's own state one pass earlier; for j=1 the state is zeroed instead), zero.
usage: swap2.py SEED N [tasks...]   SEED 777 = calibration items. No replies are generated."""
import sys, json, time, torch, collections; sys.path.insert(0, '../study2b')
from load import load; from push import Loop; from calibrate import enc
import items as I1, items2 as I2
SEED, N, R = int(sys.argv[1]), int(sys.argv[2]), 3; DON = ['twin', 'far', 'mean', 'stall', 'zero']
TASKS = dict(fact2=(I2, 'fact', 2), day1=(I2, 'day', 1), sum1=(I1, 'sum', 1), expr1=(I2, 'expr', 1), expr2=(I2, 'expr', 2))
names = sys.argv[3:] or list(TASKS); tok, m, text = load('varloop'); L = Loop(text); C = text.config; tid = lambda s: tok.encode(s, add_special_tokens=False)[0]
def logits(ids, Rn, push=None, n=1):
    C.loop_num_passes = Rn; L.push = push or {}; l = m(input_ids=ids.expand(n, -1), use_cache=False, logits_to_keep=1).logits[:, -1].float(); L.push = {}; return l.cpu()
cpu = lambda tr: {p: tuple(t[0].float().cpu() for t in v) for p, v in tr.items()}
t0 = time.time(); out = open(f'results/swap2_{SEED}.jsonl', 'a')
with torch.no_grad():
    for name in names:
        mod, t, k = TASKS[name]; P = [p for p in mod.items(t, k, 8*N, SEED) if enc(tok, p[0][0]).shape[1] == enc(tok, p[1][0]).shape[1]]
        T0 = collections.Counter(enc(tok, p[0][0]).shape[1] for p in P).most_common(1)[0][0]; P = [p for p in P if enc(tok, p[0][0]).shape[1] == T0][:N]      # one length, so every problem can be a donor
        X = [enc(tok, p[0][0]) for p in P]; ic = [tid(c) for c in P[0][2]]; pick = lambda l: P[0][2][int(l[ic].argmax())]; base = []; TR = []; TW = []
        for p, x in zip(P, X):
            b = {Rn: pick(logits(x, Rn)[0]) for Rn in (1, 2, 3)}; TR.append(cpu(L.trace)); logits(enc(tok, p[1][0]), R); TW.append(cpu(L.trace)); base.append(b)
        for i, (p, x) in enumerate(zip(P, X)):
            rows = [(j, d) for j in (1, 2) for d in DON]; n = 1+len(rows); push = {}; f = (i+7) % len(P)
            for j in (1, 2):
                a_, b_ = torch.zeros(n, T0, *TR[i][j][0].shape[1:]), torch.zeros(n, T0, TR[i][j][1].shape[-1])
                for w, (jj, d) in enumerate(rows):
                    if jj != j: continue
                    for z, tgt in enumerate((a_, b_)):
                        own = TR[i][j][z]
                        don = dict(twin=lambda: TW[i][j][z], far=lambda: TR[f][j][z], mean=lambda: torch.stack([TR[q][j][z] for q in range(len(P)) if q != i]).mean(0),
                                   stall=lambda: TR[i][j-1][z] if j > 1 else torch.zeros_like(own), zero=lambda: torch.zeros_like(own))[d]()
                        tgt[1+w] = don-own
                push[j] = (a_, b_)
            l = logits(x, R, push, n)
            # skip ahead: only 2 passes in total; the state after pass 1 is replaced by a state taken after pass 2 (of 3-pass runs), or by controls
            others = [q for q in range(len(P)) if q != i]; sk = dict(mean2=lambda z: torch.stack([TR[q][2][z] for q in others]).mean(0), own2=lambda z: TR[i][2][z], mean1=lambda z: torch.stack([TR[q][1][z] for q in others]).mean(0))
            a_, b_ = torch.zeros(1+len(sk), T0, *TR[i][1][0].shape[1:]), torch.zeros(1+len(sk), T0, TR[i][1][1].shape[-1])
            for w, d in enumerate(sk): a_[1+w], b_[1+w] = sk[d](0)-TR[i][1][0], sk[d](1)-TR[i][1][1]
            l2 = logits(x, 2, {1: (a_, b_)}, 1+len(sk)); skip = dict(same0=pick(l2[0]), **{d: pick(l2[1+w]) for w, d in enumerate(sk)})
            out.write(json.dumps(dict(task=name, i=i, a=p[0][1], a2=p[1][1], far=P[f][0][1], base=base[i], same0=pick(l[0]), rows={f'{j}_{d}': pick(l[1+w]) for w, (j, d) in enumerate(rows)}, skip=skip))+'\n'); out.flush()
        print(name, 'done', len(P), round(time.time()-t0), flush=True)
