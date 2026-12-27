"""Problems that need k serial steps, each with a one-token answer and a twin that differs in one token. Seeded.
chain: follow letter rules k times. sum: k additions or subtractions, every value 0..9. ref: k references between variables."""
import random
LET = list('BCDFGHJKLMNPQRSTVWXZ')
def chain(rng, k, n=8):
    nodes = rng.sample(LET, n); nxt = {nodes[i]: nodes[(i+1) % n] for i in range(n)}; rules = [f'{a} goes to {b}.' for a, b in nxt.items()]; rng.shuffle(rules)
    def ask(s):
        x = s
        for _ in range(k): x = nxt[x]
        return f"Here are some rules.\n" + '\n'.join(rules) + f"\nStart at {s} and apply the rules {k} time{'s' if k > 1 else ''}. Which letter do you reach? Answer with the letter only.", x
    s, t = rng.sample(nodes, 2); return ask(s), ask(t), nodes
def sum_(rng, k):
    def ops(v):
        o = []
        for _ in range(k):
            w = rng.choice([x for x in range(10) if x != v]); o.append(w-v); v = w
        return o
    a = rng.randrange(10); o = ops(a); b = rng.choice([x for x in range(10) if x != a and all(0 <= x+sum(o[:i+1]) <= 9 for i in range(k))] or [None])
    if b is None: return sum_(rng, k)
    def ask(s): return f"Start with {s}. " + ' '.join(f"{'Add' if d > 0 else 'Subtract'} {abs(d)}." for d in o) + " Which number do you have now? Answer with the number only.", str(s+sum(o))
    return ask(a), ask(b), [str(i) for i in range(10)]
def ref(rng, k, nb=4):
    names = rng.sample(LET, nb+k); base, links = names[:nb], names[nb:]; vals = rng.sample(range(10), nb)
    def ask(src):
        lines = [f'{b} = {v}' for b, v in zip(base, vals)] + [f'{links[0]} = {src}'] + [f'{links[i]} = {links[i-1]}' for i in range(1, k)]; r = random.Random(rng0); r.shuffle(lines)
        return '\n'.join(lines) + f"\nWhat is the value of {links[-1]}? Answer with the number only.", str(vals[base.index(src)])
    rng0 = rng.random(); s, t = rng.sample(base, 2); return ask(s), ask(t), [str(i) for i in range(10)]
MAKE = dict(chain=chain, sum=sum_, ref=ref)
def items(task, k, n, seed):
    rng = random.Random(f'{task}-{k}-{seed}'); return [MAKE[task](rng, k) for _ in range(n)]
if __name__ == '__main__':
    for t in MAKE:
        (q, a), (q2, a2), c = items(t, 3, 1, 0)[0]; print(q, '->', a, '\nTWIN', q2.split('\n')[-1] if t != 'ref' else [l for l in q2.split('\n') if l not in q.split('\n')], '->', a2, '\n')
