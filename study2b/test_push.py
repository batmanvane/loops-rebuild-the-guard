"""Checks of push.py on a tiny random model (CPU, seconds). Every check compares with the untouched reference code."""
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextModel
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from push import Loop
torch.manual_seed(0)
c = Inkling2LoopTextConfig(vocab_size=100, unpadded_vocab_size=100, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=8, d_rel=4, rel_extent=32, sliding_window_size=16,
    moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2, loop_gate_rank=8, eos_token_id=1)
m = Inkling2LoopTextModel(c).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():       # zero or empty initial values would make a push invisible
        if p.dim() > 0: p.normal_(0, .2)
x = torch.randint(0, 100, (1, 12)); run = lambda: m(input_ids=x, use_cache=False).last_hidden_state
ok = lambda name, c: (print('ok  ' if c else 'FAIL', name), bad.append(name) if not c else None); bad = []
with torch.no_grad():
    for R in range(1, 6):
        c.loop_num_passes = m.config.loop_num_passes = R
        ref = run(); L = Loop(m); y = run(); T = L.trace
        ok(f'R={R} hooks change nothing', torch.equal(ref, y)); ok(f'R={R} one state per pass', sorted(T) == list(range(1, R+1)))
        ok(f'R={R} shapes', all(a.shape == (1, 12, 1, 32) and b.shape == (1, 12, 32) for a, b in T.values()))
        for p in range(1, R+1):
            z = [torch.zeros_like(t) for t in T[p]]; L.push = {p: z}; ok(f'R={R} p={p} zero push', torch.equal(run(), ref))
            for w, name in enumerate(('mid', 'end')):
                d = [None, None]; d[w] = torch.randn_like(T[p][w]); L.push = {p: d}; y = run(); U = L.trace
                ok(f'R={R} p={p} {name} push reaches the output', (y-ref).abs().max() > 1e-5)
                ok(f'R={R} p={p} {name} earlier passes untouched', all(torch.equal(U[q][i], T[q][i]) for q in range(1, p+1) for i in (0, 1)))
        L.push = {}; L.close(); ok(f'R={R} closed', torch.equal(run(), ref))
    # the state after pass p must not depend on the total number of passes, and must equal the output state of the last looped layer
    S = {}
    for R in (2, 5):
        m.config.loop_num_passes = R; L = Loop(m); g = []; h = m.layers[17].register_forward_hook(lambda a, b, o: g.append(o.clone())); run(); S[R] = L.trace; L.close(); h.remove()
        ok(f'R={R} end state is the last looped layer', all(torch.equal(g[p-1], S[R][p][1]) for p in S[R]))
    ok('pass 1 and 2 agree between R=2 and R=5', all(torch.equal(S[2][p][i], S[5][p][i]) for p in (1, 2) for i in (0, 1)))
    # independent reference: (1) end push = editing the output of the last looped layer; (2) last pass: rerun all layers after the loop by hand
    for R in (1, 3, 5):
        m.config.loop_num_passes = R; L = Loop(m); run(); T = L.trace
        for p in range(1, R+1):
            d = torch.randn_like(T[p][1]); L.push = {p: (None, d)}; y = run(); L.push = {}; n = [0]
            def edit(a, b, o):
                n[0] += 1; return o+d if n[0] == p else None
            h = m.layers[17].register_forward_hook(edit); z = run(); h.remove(); ok(f'R={R} p={p} end push equals edited layer output', torch.allclose(y, z, atol=1e-5) and not torch.allclose(y, ref, atol=1e-5))
        kw, B, H = {}, [], []
        hs = [m.layers[i].register_forward_pre_hook(lambda a, x, k, i=i: kw.__setitem__(i, k) or (B.append(x[1].clone()), H.append(x[0].clone())) and None, with_kwargs=True) for i in range(18, 24)]
        run(); [h.remove() for h in hs]; dm, de = torch.randn_like(T[R][0]), torch.randn_like(T[R][1])
        L.push = {R: (dm, de)}; y = run(); L.push = {}; L.close(); b, h = B[0].clone(), H[0]+de; b[..., 2:, :] += dm
        for i in range(18, 24):
            o = m.layers[i](h, b, **kw[i])
            if m.layers[i].is_block_boundary: b = torch.cat([b, h.unsqueeze(-2)], -2)
            h = o
        ok(f'R={R} last-pass push equals rerun by hand', torch.allclose(y, m.norm(m.final_input(b, h)[0]).to(y.dtype), atol=1e-5))
print('ALL PASSED' if not bad else f'{len(bad)} FAILED'); raise SystemExit(bool(bad))
