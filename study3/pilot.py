"""Pilot for study 3 (calibration items only, seed 777; never used as test items). How many passes does varloop need for k serial steps
when the answer is opened directly? Prints accuracy by task, steps and number of passes. No state is touched."""
import sys, json, time, torch, collections; sys.path.insert(0, '../study2b')
from load import load; from calibrate import enc; from items import items, MAKE
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; KS = [1, 2, 3, 4, 5, 6]; tok, m, text = load('varloop'); C = text.config; out = {}; t0 = time.time()
tid = lambda s: tok.encode(s, add_special_tokens=False)[-1]
with torch.no_grad():
    for task in MAKE:
        for k in KS:
            its = items(task, k, N, 777); by = collections.defaultdict(list)
            for (q, a), _, cand in its: x = enc(tok, q); by[x.shape[1]].append((x, tid(a), [tid(c) for c in cand]))
            acc = {R: [0, 0, 0.] for R in range(1, 6)}
            for g in by.values():
                X = torch.cat([x for x, _, _ in g])
                for R in range(1, 6):
                    C.loop_num_passes = R; l = m(input_ids=X, use_cache=False, logits_to_keep=1).logits[:, -1].float(); p = l.softmax(-1)
                    for j, (_, a, c) in enumerate(g):
                        acc[R][0] += int(c[l[j, c].argmax().item()] == a); acc[R][1] += int(l[j].argmax().item() == a); acc[R][2] += p[j, c].sum().item()
            out[f'{task}_{k}'] = {R: [round(v/N, 3) for v in a] for R, a in acc.items()}
            print(f'{task:6s} k={k} lengths {len(by)} | among candidates by passes 1..5:', [out[f"{task}_{k}"][R][0] for R in range(1, 6)], '| strict:', [out[f"{task}_{k}"][R][1] for R in range(1, 6)], '| mass on candidates:', [round(out[f"{task}_{k}"][R][2], 2) for R in range(1, 6)], round(time.time()-t0), 's', flush=True)
json.dump(out, open('results/pilot.json', 'w'), indent=1)
