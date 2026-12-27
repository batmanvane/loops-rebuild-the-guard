"""Collects everything the film draws into data/film.json. All values come from the result files."""
import json, os, re, numpy as np
P = '../'; D = P+'video3/'; r3 = lambda a: np.round(np.array(a, float), 3).tolist()
N = json.load(open(D+'data/numbers.json')); R2 = json.load(open(P+'results/results2.json')); B = R2['B']
L = json.load(open(D+'picked.json')) if os.path.exists(D+'picked.json') else [dict(l, dur=len(l['text'].split())/2.95+.3, file='') for l in json.load(open(D+'lines.json'))]
t = 1.2
for l in L: l['t'] = round(t, 3); t += l['dur']+l['pause']
END = t; out = dict(lines=[{k: l[k] for k in ('scene', 'text', 't', 'dur', 'pause')} for l in L], end=round(END, 3), total=round(END+9, 3), N=N)
O = json.load(open(P+'results/B/ouro14_learned.json'))['rec']['add'][14]['text']; assert O['0'] == O['base']
out['soup'] = dict(req='Create a recipe for a Creamy Tomato Soup.', yes=O['0'].strip(), no=O['3'].strip())
# clouds: align the two free axes of each loop with the loop before (sign and rotation are arbitrary in a projection)
S = json.load(open(D+'data/ouro_states.json')); prev = None; C = []
for k, lp in enumerate(S['loops']):
    g, b = np.array(lp['good']), np.array(lp['bad']); pool = np.r_[g, b][:, 1:]; Rm = np.eye(2)
    if prev is not None: U, _, Vt = np.linalg.svd(pool.T@prev); Rm = U@Vt                       # orthogonal Procrustes onto the loop before
    f = lambda a: np.c_[np.array(a)[:, :1], np.array(a)[:, 1:]@Rm]; prev = pool@Rm
    C.append(dict(good=r3(f(g)), bad=r3(f(b)), push=[r3(f(p)) if p else None for p in lp['push']]))
out['clouds'] = C
for kind in ('reread', 'carry'):
    F = json.load(open(f'{P}results/A/heat_{kind}_0.0_m_200.json'))['footage']['0']; out['rod_'+kind] = dict(off=r3(F['off']), on=r3(F['on']), pushed=r3(F['pushed']), push_loop=F['push_loop'], dist=r3(F['state_dist']))
V = [json.loads(l) for l in open(P+'study2b/results/varloop.jsonl')]; K = [json.loads(l) for l in open(P+'study2b/results/inkling2mini.jsonl')]; dots = []
for p in range(1, 6):
    b, g, x = (np.array([r[k][s] for r in V]) for k, s in (('base', str(p)), ('guarded', str(p)), ('push', f'{p}_1'))); dots.append((x-b)/(g.mean()-b.mean()))
out['dots'] = r3(dots); assert np.allclose(np.mean(dots, 1), N['sweep'], atol=1e-6)
hk = B['huginn_rule']['K']
out['five'] = [dict(name='Huginn 3.5B', sub=f'{hk} loops', pts=[[hk-1-j, v[0]] for j, v in zip(B['huginn_rule']['J'], B['huginn_rule']['add_tmpl'])]),
               dict(name='Ouro 1.4B', sub='4 loops', pts=[[3-j, v[0]] for j, v in zip(B['ouro14_learned']['J'], B['ouro14_learned']['add_tmpl'])]),
               dict(name='Ouro 2.6B', sub='4 loops', pts=[[3-j, v[0]] for j, v in zip(B['ouro26_learned']['J'], B['ouro26_learned']['add_tmpl'])]),
               dict(name='varloop 26B', sub='3 passes', pts=[[3-p, x] for p, x in zip((1, 2, 3), N['v3'])]),
               dict(name='Inkling 2 Mini', sub='3 passes', pts=[[3-p, x] for p, x in zip((1, 2, 3), N['k3'])])]
out['pairs'] = [[p[0], p[2], p[3], p[4], p[5]] for p in R2['H3']['pairs']]
nice = lambda s: s.replace('ouro14', 'Ouro 1.4B').replace('ouro26', 'Ouro 2.6B').replace('huginn', 'Huginn').replace('>=', '≥').replace('nudge', 'push')
out['verdicts'] = [[nice(c.strip()) for c in r.split('|')[1:3]]+['NOT' in r.split('|')[3]] for r in open(P+'results/VERDICTS.md') if re.match(r'\|H\d', r)]
json.dump(out, open(D+'data/film.json', 'w')); print('total', out['total'], 'lines', len(L), os.path.getsize(D+'data/film.json')//1024, 'kB', 'picked' if os.path.exists(D+'picked.json') else 'ESTIMATED timings')
print('carry dist', out['rod_carry']['dist'][-1], 'reread dist', out['rod_reread']['dist'][-1])
