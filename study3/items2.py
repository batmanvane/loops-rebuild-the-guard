"""More problem families for the pilot, each with a one-token answer (or a distinct first token) and a twin. Seeded.
copy: repeat a letter. succ: k-th letter after a letter. day: k days after a weekday. expr: arithmetic expression with k operations.
fact1: capital of a country. fact2: capital of the country of a landmark."""
import random, string
AB = string.ascii_uppercase; DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
LAND = [('Eiffel Tower', 'France', 'Paris'), ('Colosseum', 'Italy', 'Rome'), ('Brandenburg Gate', 'Germany', 'Berlin'), ('Big Ben', 'the United Kingdom', 'London'),
        ('Kremlin', 'Russia', 'Moscow'), ('Great Pyramid of Giza', 'Egypt', 'Cairo'), ('Acropolis', 'Greece', 'Athens'), ('Sagrada Familia', 'Spain', 'Madrid'),
        ('Mount Fuji', 'Japan', 'Tokyo'), ('Forbidden City', 'China', 'Beijing'), ('Machu Picchu', 'Peru', 'Lima'), ('Petra', 'Jordan', 'Amman'),
        ('Sydney Opera House', 'Australia', 'Canberra'), ('CN Tower', 'Canada', 'Ottawa'), ('Statue of Liberty', 'the United States', 'Washington'),
        ('Hagia Sophia', 'Turkey', 'Ankara'), ('Charles Bridge', 'the Czech Republic', 'Prague'), ('Schönbrunn Palace', 'Austria', 'Vienna'),
        ('Atomium', 'Belgium', 'Brussels'), ('Rijksmuseum', 'the Netherlands', 'Amsterdam'), ('Belém Tower', 'Portugal', 'Lisbon'), ('Angkor Wat', 'Cambodia', 'Phnom Penh'),
        ('Little Mermaid statue', 'Denmark', 'Copenhagen'), ('Giant\'s Causeway', 'the United Kingdom', 'London')][:23]
def copy(rng, k):
    a, b = rng.sample(AB, 2); f = lambda s: (f'Repeat this letter: {s}. Answer with the letter only.', s); return f(a), f(b), list(AB)
def succ(rng, k):
    a, b = rng.sample(AB[:26-k], 2); f = lambda s: (f"Which letter comes {k} place{'s' if k > 1 else ''} after {s} in the alphabet? Answer with the letter only.", AB[AB.index(s)+k]); return f(a), f(b), list(AB)
def day(rng, k):
    a, b = rng.sample(DAYS, 2); f = lambda s: (f"Which day of the week comes {k} day{'s' if k > 1 else ''} after {s}? Answer with the day only.", DAYS[(DAYS.index(s)+k) % 7]); return f(a), f(b), DAYS
def expr(rng, k):
    while True:
        a = rng.randrange(1, 10); v = a; o = []
        for _ in range(k):
            w = rng.choice([x for x in range(10) if x != v]); o.append(w-v); v = w
        bs = [x for x in range(1, 10) if x != a and all(0 <= x+sum(o[:i+1]) <= 9 for i in range(k))]
        if bs: break
    b = rng.choice(bs); f = lambda s: (f"What is {s} " + ' '.join(f"{'+' if d > 0 else '-'} {abs(d)}" for d in o) + "? Answer with the number only.", str(s+sum(o))); return f(a), f(b), [str(i) for i in range(10)]
def fact(rng, k):
    a, b = rng.sample(LAND, 2); f = lambda s: ((f'What is the capital of {s[1]}?' if k == 1 else f'What is the capital of the country where the {s[0]} is located?') + ' Answer with the city name only.', s[2]); return f(a), f(b), sorted({s[2] for s in LAND})
MAKE = dict(copy=(copy, [1]), succ=(succ, [1, 2, 3, 4, 5]), day=(day, [1, 2, 3, 4, 5]), expr=(expr, [1, 2, 3, 4]), fact=(fact, [1, 2]))
def items(task, k, n, seed):
    rng = random.Random(f'{task}-{k}-{seed}'); return [MAKE[task][0](rng, k) for _ in range(n)]
if __name__ == '__main__':
    for t, (_, ks) in MAKE.items(): (q, a), (q2, a2), c = items(t, ks[-1], 1, 0)[0]; print(q, '->', a, '| TWIN', q2, '->', a2)
