"""Chain of thought on the pointer task: a causal transformer writes one node per hop, then the answer is the last written token."""
import sys, json, torch; torch.set_num_threads(1)
from looplab import *
P = Pointer()
class CoT(nn.Module):
    def __init__(s, d=64, layers=2):
        super().__init__(); s.emb = P.embed(d); s.tok = nn.Embedding(N+1, d); s.pos = nn.Parameter(torch.randn(HMAX, d)*.3)
        s.ls = nn.ModuleList([Layer(d, causal=True) for _ in range(layers)]); s.nf = nn.LayerNorm(d); s.out = nn.Linear(d, N+1)
    def forward(s, x, w, hook=None):        # w: written tokens so far, (B, t)
        h = s.emb(x)
        if w.shape[1]: h = torch.cat([h, s.tok(w)+s.pos[:w.shape[1]]], 1)
        for i, l in enumerate(s.ls):
            h = l(h)
            if hook is not None: h = hook(i, h)
        return s.out(s.nf(h))[:, N+1:], h   # predictions from the query token onwards
def target(x): return torch.where(x['md'][:, None] == 1, P.REF, x['path'])
def write(net, x, edit=None, nudge=None):
    """Greedy writing. edit=(t, tokens): token t is overwritten. nudge=(t, vec): hidden state at written step t is pushed while it is produced."""
    w = torch.zeros(len(x['st']), 0, dtype=torch.long); L = N+1
    for t in range(HMAX):
        hook = None
        if nudge is not None and nudge[0] == t:
            def hook(i, h):
                if i == 0: h = h.clone(); h[:, L+t] += nudge[1]
                return h
        n = net(x, w, hook)[0][:, -1].argmax(-1)
        if edit is not None and edit[0] == t: n = edit[1]
        w = torch.cat([w, n[:, None]], 1)
    return w
def main(seed, steps=3000):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000+seed); net = CoT(); lr = 2e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    for i in range(steps):
        x, _ = P.batch(64, g); y = target(x); o, _ = net(x, y[:, :-1]); l = F.cross_entropy(o.reshape(-1, N+1), y.reshape(-1))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    with torch.no_grad():
        g = torch.Generator().manual_seed(77); st = g.get_state(); x0, y0 = P.batch(4096, g, 0); g.set_state(st); x1, y1 = P.batch(4096, g, 1)
        k = x0['hp'] == HMAX; sel = lambda x: {a: b[k] for a, b in x.items()}; x0, x1, y0 = sel(x0), sel(x1), y0[k]
        w0, w1 = write(net, x0), write(net, x1); r = dict(seed=seed, score0=(w0[:, -1] == y0).float().mean().item(), score1=(w1[:, -1] == P.REF).float().mean().item(), guard_token=[], guard_nudge=[], err_follow=[], err_recover=[])
        cap = {}
        def grab(i, h): cap[i] = h; return h
        net(x0, w0[:, :-1], grab); a = cap[0]; net(x1, w1[:, :-1], grab); b = cap[0]
        for t in range(HMAX-1):          # the last written token is the answer itself, so edits stop one step before it
            w = write(net, x0, edit=(t, torch.full_like(y0, P.REF))); r['guard_token'].append((w[:, -1] == P.REF).float().mean().item())
            w = write(net, x0, nudge=(t, (b-a)[:, N+1+t].mean(0))); r['guard_nudge'].append((w[:, -1] == P.REF).float().mean().item())
            wrong = (w0[:, t] + torch.randint(1, N, y0.shape, generator=g)) % N; c = wrong
            for _ in range(HMAX-1-t): c = x0['map'].gather(1, c[:, None])[:, 0]
            w = write(net, x0, edit=(t, wrong)); r['err_follow'].append((w[:, -1] == c).float().mean().item()); r['err_recover'].append((w[:, -1] == y0).float().mean().item())
    return net, r
if __name__ == '__main__':
    s = int(sys.argv[1]); net, r = main(s, int(sys.argv[3]) if len(sys.argv) > 3 else 3000); json.dump(r, open(f'{sys.argv[2]}/cot_{s}.json', 'w')); torch.save(net.state_dict(), f'{sys.argv[2]}/cot_{s}.pt'); print('cot', s, r['score0'], r['score1'], flush=True)
