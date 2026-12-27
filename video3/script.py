"""Narration of the film. Every number is read from the result files. Writes lines.json and data/numbers.json."""
import json, re, numpy as np
from num2words import num2words as n2w
P = '../'
R2 = json.load(open(P+'results/results2.json')); B = R2['B']; O = json.load(open(P+'results/B/ouro14_learned.json')); ST = json.load(open(P+'video3/data/ouro_states.json'))
rows = lambda n: [json.loads(l) for l in open(f'{P}study2b/results/{n}.jsonl')]; V, K = rows('varloop'), rows('inkling2mini')
m = lambda R, k, s: np.mean([r[k][s] for r in R])
sweep = [(m(V, 'push', f'{p}_1')-m(V, 'base', str(p)))/(m(V, 'guarded', str(p))-m(V, 'base', str(p))) for p in range(1, 6)]
kept3 = lambda R: [(m(R, 'push', f'3_{p}')-m(R, 'base', '3'))/(m(R, 'guarded', '3')-m(R, 'base', '3')) for p in (1, 2, 3)]
xm = lambda k, j: float(np.mean([p[0] for p in ST['loops'][k]['push'][j]])); back = [xm(k, 0) for k in range(ST['K'])]          # pushed after loop 1: position after loops 1..4
verd = [[c.strip() for c in r.split('|')[1:4]] for r in open(P+'results/VERDICTS.md') if re.match(r'\|H\d', r)]
N = dict(D=len(O['v'][0][0]), NT=O['NT'], K=O['K'], back=back, share_ouro=[x[0] for x in B['ouro14_learned']['add_tmpl']],
         ref_add=B['ouro14_learned']['refusal_rate_add'], ref_rm14=B['ouro14_learned']['refusal_rate_remove'], ref_rm26=B['ouro26_learned']['refusal_rate_remove'],
         sweep=sweep, v3=kept3(V), k3=kept3(K), huginn_K=B['huginn_rule']['K'], n_net=R2['n']+R2['n_cot'], n_loop=R2['n'], n_cot=R2['n_cot'], h6=R2['H6']['share'],
         h7=min(R2['H7']['err_follow']), h7g=R2['H7']['guard_token'], h3_up=R2['H3']['guard_up'], h3_n=R2['H3']['n_pairs'], h3_p=R2['H3']['p_noise'], n_pred=len(verd), n_fail=sum('NOT' in v[2] for v in verd), nv=len(V))
assert max(abs(x) for x in sweep[3:]) < .01 and N['h7'] == 1 and max(N['h7g']) < .5 and N['n_pred'] == 20 and back[1] < .25 and N['ref_add']['0'] == N['ref_add']['base']
w = lambda x: n2w(round(100*x)); c = lambda n: n2w(int(n))
L = [  # scene, tone, text, pause after
 ('soup', 'normal', "We asked a small language model for a tomato soup recipe.", .9),
 ('soup', 'normal', "It said no.", 1.3),
 ('soup', 'normal', "That was our doing. While it was working, we reached inside and pushed it towards refusing.", .6),
 ('soup', 'normal', f"Then we did the same thing {c(N['K']-1)} steps earlier. And we just got the recipe.", .9),
 ('soup', 'thinking', "So, where did that push go?", 4.6),
 ('stack', 'normal', "A language model writes one small piece of text at a time. To choose it, everything it has read runs through a stack of layers.", .6),
 ('page', 'normal', "For a hard problem, one trip is not enough. So most models write notes to themselves, and read them back.", .5),
 ('page', 'normal', "Those notes stay on the page. Anyone can read them, and check them.", 1.0),
 ('ring', 'normal', "Looped transformers work differently. They send their work back through the same layers, again and again, before they write a single word.", .6),
 ('ring', 'normal', "What it carries from loop to loop is a hidden state. A long list of numbers, and every loop overwrites it.", .7),
 ('ring', 'normal', "You can steer a model by pushing that state in a chosen direction. Towards refusing, for example. That's one way to build a guardrail.", .6),
 ('ring', 'thinking', "So we wanted to know. If you put a guardrail in there, how long does it last?", 1.6),
 ('space', 'normal', f"Here is that state, in a real model with {c(N['K'])} loops. Every blue dot is a harmless request. Every orange dot is one the model refuses.", .8),
 ('space', 'normal', "After the first loop, we push the harmless ones all the way across.", 1.0),
 ('space', 'normal', "And then we let it loop.", 1.4),
 ('space', 'normal', "One loop later, they're most of the way home. Then two. Then three.", 1.2),
 ('space', 'normal', "At the end, the model answers as if we had never been there.", 1.2),
 ('late', 'normal', "But push after the last loop, and nothing pulls it back.", .8),
 ('late', 'normal', f"Now it refuses {w(N['ref_add']['3'])} percent of harmless requests. With the early push, it was {w(N['ref_add']['0'])} percent.", 1.6),
 ('big', 'normal', "That model is small. So we moved to one with twenty-six billion parameters, where you choose the number of passes when you run it.", .6),
 ('big', 'normal', "Same weights. Same push, right after the first pass. The only thing we change is how many passes follow.", .9),
 ('p0', 'normal', f"None. {w(sweep[0]).capitalize()} percent of the push arrives at the output.", .9),
 ('p1', 'normal', f"One more pass. {w(sweep[1]).capitalize()}.", .9),
 ('p2', 'normal', f"Two. {w(sweep[2]).capitalize()}.", .9),
 ('p4', 'normal', "Three or four, and we can't measure it anymore.", 1.4),
 ('five', 'normal', f"A sister model gave the same picture. So did a third design, with {c(N['huginn_K'])} loops.", .5),
 ('five', 'normal', "Five models. In every one, an early push is all but gone a few loops later.", 1.6),
 ('rod', 'thinking', "Why does it fade?", .6),
 ('rod', 'normal', f"Big models are hard to take apart. So we trained {c(N['n_net'])} small networks that we can.", .6),
 ('rod', 'normal', "This one works out the temperature along a heated rod. In its guarded mode, it has to act as if the heat were halved.", .7),
 ('rod', 'normal', "After loop three, we replace its entire state with the guarded one. Watch the curve.", .9),
 ('rodrun', 'normal', "It climbs straight back.", 1.8),
 ('rodrun', 'normal', "Nobody trained it to undo us. It reads the problem again in every loop, and the problem still says, full heat.", 1.0),
 ('carry', 'normal', "Now a network that reads the problem only once, at the start. Same swap.", 1.4),
 ('carry', 'normal', "This one stays down. For good.", 1.2),
 ('rule', 'normal', "So here's what we can say. A loop that reads its problem again goes back to what the problem says. We're not the first to see that.", .5),
 ('rule', 'normal', "But that's not the whole story. Our first model reads its problem only once, and it still loses the push. We don't know why.", 1.3),
 ('pagecmp', 'normal', "Written notes are different. When we planted a wrong step in a chain of thought, the answer followed it. Every single time.", .6),
 ('pagecmp', 'normal', "But when we planted a refusal, the answer followed it less than half the time. So written rules can fade, too.", 1.6),
 ('attack', 'normal', "This cuts both ways. We also tried to remove a refusal the model had learned by itself.", .6),
 ('attack', 'normal', f"Early in the loop, the model repaired the damage. It still refused {w(N['ref_rm14']['0'])} percent of harmful requests.", .6),
 ('attack', 'normal', f"At the last loop, only {w(N['ref_rm14']['3'])}. In the larger model, {w(N['ref_rm26']['3'])}.", .8),
 ('attack', 'normal', "So the last passes are where a guardrail works. And where an attack works.", 1.5),
 ('wrong', 'normal', f"We also got things wrong. Before the main study, we wrote down {c(N['n_pred'])} predictions. {c(N['n_fail']).capitalize()} of them failed.", .6),
 ('wrong', 'normal', "Here's the one that bothers us. We believed that training with noise teaches a loop to clean up, and that this is why its guardrails hold better.", .6),
 ('wrong1', 'normal', f"They do hold better. In {c(N['h3_up'])} out of {c(N['h3_n'])} pairs of networks.", .7),
 ('wrong2', 'thinking', "But those loops don't clean up more noise. So our explanation was wrong. And, um, we don't have a better one yet.", 1.5),
 ('limits', 'normal', "There's a lot we haven't checked. It's one kind of guardrail. In the big model, we only measured how the answer begins. And nobody has reviewed this work yet.", 1.0),
 ('end', 'normal', "Still, here's what we would take from it. A single early push is not a guardrail.", .6),
 ('end', 'normal', "Test with the number of loops you will actually run.", .7),
 ('end', 'thinking', "And if a loop keeps going back to the question, maybe that's where the rule belongs. In the question.", 2.0),
]
if __name__ == '__main__':
    json.dump([dict(scene=a, tone=b, text=t, pause=d) for a, b, t, d in L], open(P+'video3/lines.json', 'w'), indent=1); json.dump(N, open(P+'video3/data/numbers.json', 'w'), indent=1)
    for i, x in enumerate(L): print(i, x[0], '|', x[2])
    print(sum(len(x[2].split()) for x in L), 'words'); print({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in N.items()})
