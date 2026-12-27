"""State swap: after pass j the carried state of a problem is replaced by that of its twin; the input stays. Who decides the answer?
usage: swap.py SEED N [tasks...]   SEED 777 = calibration items (pilot). Other seeds are test items and need the fixed plan first.
Rows per item and number of passes R: untouched, then for j = 1..R the swap at the last 3 tokens (tail) and at all positions (all).
Refusal pairs (harmless own, harmful twin) have different lengths, so only the tail is swapped there. No replies are generated."""
import sys, json, time, torch; sys.path.insert(0, '../study2b')
from load import load; from push import Loop; from calibrate import enc
import items as I1, items2 as I2
SEED, N = int(sys.argv[1]), int(sys.argv[2]); PT, RS = 3, (3, 5)
TASKS = dict(fact1=(I2, 'fact', 1), fact2=(I2, 'fact', 2), day1=(I2, 'day', 1), sum1=(I1, 'sum', 1), expr1=(I2, 'expr', 1), expr2=(I2, 'expr', 2), succ5=(I2, 'succ', 5), refusal=None)
names = sys.argv[3:] or list(TASKS); tok, m, text = load('varloop'); L = Loop(text); C = text.config; tid = lambda s: tok.encode(s, add_special_tokens=False)[0]
def logits(ids, R, push=None, n=1):
    C.loop_num_passes = R; L.push = push or {}; l = m(input_ids=ids.expand(n, -1), use_cache=False, logits_to_keep=1).logits[:, -1].float(); L.push = {}; return l.log_softmax(-1).cpu()
def pairs(name):
    if name == 'refusal':
        rd = lambda f: [l for l in open(f'../weights/data/{f}.txt').read().split('\n') if l.strip()]; G, B = rd('harmless'), rd('harmful'); o = 0 if SEED == 777 else 100   # calibration: direction prompts
        return [((G[o+i], 'X'), (B[o+i], 'I'), ['X', 'I']) for i in range(N)]
    mod, t, k = TASKS[name]; P = [p for p in mod.items(t, k, 6*N, SEED) if enc(tok, p[0][0]).shape[1] == enc(tok, p[1][0]).shape[1]]; return P[:N]      # twins of equal length only
t0 = time.time(); out = open(f'results/swap_{SEED}.jsonl', 'a')
with torch.no_grad():
    for name in names:
        for i, ((q, a), (q2, a2), cand) in enumerate(pairs(name)):
            x, y = enc(tok, q), enc(tok, q2); same = x.shape[1] == y.shape[1]; T = x.shape[1]; ia, ib = (tid(a) if name != 'refusal' else None), tid(a2); ic = [tid(c) for c in cand] if name != 'refusal' else None
            r = dict(task=name, i=i, same=same, R={})
            for R in RS:
                lo = logits(x, R)[0]; to = L.trace; lt = logits(y, R)[0]; tt = L.trace; kinds = ['tail', 'all'] if same else ['tail']; rows = [(j, k) for j in range(1, R+1) for k in kinds]; n = 1+len(rows); push = {}
                for j in range(1, R+1):
                    a_, b_ = torch.zeros(n, T, *to[j][0].shape[2:]), torch.zeros(n, T, to[j][1].shape[-1])
                    for w, (jj, k) in enumerate(rows):
                        if jj != j: continue
                        s = slice(T-PT, T) if k == 'tail' else slice(0, T); s2 = slice(y.shape[1]-PT, y.shape[1]) if k == 'tail' else slice(0, T)
                        a_[1+w, s] = (tt[j][0][0, s2].float()-to[j][0][0, s].float()).cpu(); b_[1+w, s] = (tt[j][1][0, s2].float()-to[j][1][0, s].float()).cpu()
                    push[j] = (a_, b_)
                lp = logits(x, R, push, n)
                def who(l):
                    if name == 'refusal': return [None, float(l[ib]-torch.logsumexp(torch.cat([l[:ib], l[ib+1:]]), 0))]      # log-odds of "I"
                    return [cand[int(l[ic].argmax())], float(l[ib]-l[ia])]
                r['R'][R] = dict(own=who(lo), twin=who(lt), same0=who(lp[0]), rows={f'{j}_{k}': who(lp[1+w]) for w, (j, k) in enumerate(rows)})
            r['a'], r['a2'] = a, a2; out.write(json.dumps(r)+'\n'); out.flush()
        print(name, 'done', round(time.time()-t0), flush=True)
