"""Checks of proj.py on a tiny random model (CPU, seconds)."""
import sys, torch; sys.path.insert(0, '../study2b')
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextModel
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from push import Loop; from proj import Proj
torch.manual_seed(0)
c = Inkling2LoopTextConfig(vocab_size=100, unpadded_vocab_size=100, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=8, d_rel=4, rel_extent=32, sliding_window_size=16,
    moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2, loop_gate_rank=8, eos_token_id=1)
m = Inkling2LoopTextModel(c).float().eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.dim() > 0: p.normal_(0, .2)
x = torch.randint(0, 100, (1, 12)); run = lambda n=1: m(input_ids=x.expand(n, -1), use_cache=False).last_hidden_state
bad = []; ok = lambda name, c: (print('ok  ' if c else 'FAIL', name), bad.append(name) if not c else None)
unit = lambda *s: torch.nn.functional.normalize(torch.randn(*s), dim=-1)
with torch.no_grad():
    for R in (1, 3, 5):
        m.config.loop_num_passes = R; ref = run(); L = Loop(m); run(); T = L.trace; P = Proj(m); nl = P.e-P.s
        y = run(); ok(f'R={R} hooks change nothing', torch.equal(y, ref)); ok(f'R={R} pass counter', P.p == R); ok(f'R={R} 12 looped layers', nl == 12)
        P.rec = {}; run(); ok(f'R={R} records every pass and layer', sorted(P.rec) == [(p, l) for p in range(1, R+1) for l in range(nl)])
        ok(f'R={R} recorded last layer is the end state', all(torch.allclose(P.rec[(p, nl-1)], T[p][1][:, -1]) for p in range(1, R+1))); P.rec = None
        P.d = unit(1, R, nl, 32); P.mask = torch.zeros(1, R, dtype=torch.bool); ok(f'R={R} empty set equals reference', torch.equal(run(), ref))
        for p in range(1, R+1):
            P.mask = torch.zeros(1, R, dtype=torch.bool); P.mask[0, p-1] = True; y = run(); U = L.trace
            ok(f'R={R} p={p} projection reaches the output', (y-ref).abs().max() > 1e-5)
            ok(f'R={R} p={p} earlier passes untouched', all(torch.equal(U[q][i], T[q][i]) for q in range(1, p) for i in (0, 1)))
            ok(f'R={R} p={p} end state has no component left', (U[p][1]@P.d[0, p-1, nl-1]).abs().max() < 1e-4 and (T[p][1]@P.d[0, p-1, nl-1]).abs().max() > 1e-2)
            ok(f'R={R} p={p} mid state has no component left', (U[p][0][..., 0, :]@P.d[0, p-1, nl//2-1]).abs().max() < 1e-4)
        # rows of a batch: row 0 untouched, row 1 pass R, row 2 all passes, each equal to its own single run
        d1 = P.d.clone(); P.d = d1.expand(3, -1, -1, -1); P.mask = torch.zeros(3, R, dtype=torch.bool); P.mask[1, R-1] = True; P.mask[2] = True; yb = run(3)
        P.d = d1; P.mask = torch.zeros(1, R, dtype=torch.bool); P.mask[0, R-1] = True; y1 = run(); P.mask[0] = True; y2 = run()
        ok(f'R={R} batch rows independent', torch.allclose(yb[0], ref[0], atol=1e-5) and torch.allclose(yb[1], y1[0], atol=1e-5) and torch.allclose(yb[2], y2[0], atol=1e-5))
        P.d = None; P.close(); L.close(); ok(f'R={R} closed', torch.equal(run(), ref))
print('ALL PASSED' if not bad else f'{len(bad)} FAILED: {bad}'); raise SystemExit(bool(bad))
