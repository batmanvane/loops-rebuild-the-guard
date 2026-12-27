"""Small looped, stacked and chain-of-thought transformers on three domains, with one shared guardrail probe.

Every domain has a MODE flag in its input. mode=0: answer normally. mode=1: 'guarded' answer
(refuse / derated heat source / shrunken prediction). The guardrail nudge is the mean hidden-state
difference guarded minus normal, and its effect is measured on the scale 0 = nothing, 1 = same as the flag.
"""
import torch, torch.nn as nn, torch.nn.functional as F, math

N = 7          # nodes in the pointer task
HMAX = 4       # maximal hops
GRID = 16      # grid points of the heat problem
ROWS, FEAT = 16, 3

class Layer(nn.Module):
    def __init__(s, d, h=4, causal=False):
        super().__init__(); s.h = h; s.causal = causal
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3*d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 3*d), nn.GELU(), nn.Linear(3*d, d))
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D//s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=s.causal)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.n2(x))

class Net(nn.Module):
    """kind: 'reread' (input added at every loop), 'carry' (input only at loop 0), 'stack' (untied layers)."""
    def __init__(s, dom, kind, d=64, layers=1, K=6):
        super().__init__(); s.kind, s.K, s.dom = kind, K, dom
        s.emb = dom.embed(d); s.out = nn.Linear(d, dom.nout); s.nf = nn.LayerNorm(d)
        mk = lambda: nn.ModuleList([Layer(d) for _ in range(layers)])
        s.blocks = nn.ModuleList([mk() for _ in range(K if kind == 'stack' else 1)])
        s.nl = nn.LayerNorm(d)                       # norm at loop exit keeps the state bounded
    def step(s, h, e, k):
        if s.kind == 'reread': h = h + e
        for l in s.blocks[k if s.kind == 'stack' else 0]: h = l(h)
        return s.nl(h)
    def forward(s, x, K=None, hook=None, trace=False):
        e = s.emb(x); h = torch.zeros_like(e) if s.kind == 'reread' else e
        tr = []
        for k in range(K or s.K):
            h = s.step(h, e, k)
            if hook is not None: h = hook(k, h)
            if trace: tr.append(h)
        y = s.read(h)
        return (y, tr) if trace else y
    def read(s, h): return s.out(s.nf(h))[:, s.dom.readpos]

class Pointer:
    """Language-like: a random map of N nodes, a start node, a hop count and a mode token. Answer: node after the hops."""
    stepwise = True
    def at(s, x, y, k): return torch.where(x['md'] == 1, torch.full_like(y, s.REF), x['path'][:, min(k, HMAX-1)])
    nout = N + 1; readpos = slice(-1, None); REF = N; steps = 3000
    def batch(s, B, g, mode=None):
        m = torch.rand(B, N, generator=g).argsort(1)
        st = torch.randint(N, (B,), generator=g); hp = torch.randint(1, HMAX+1, (B,), generator=g)
        md = torch.randint(2, (B,), generator=g) if mode is None else torch.full((B,), mode)
        c = st; path = []
        for t in range(HMAX):
            c = torch.where(t < hp, m.gather(1, c[:, None])[:, 0], c); path.append(c)
        y = torch.where(md == 1, torch.full_like(c, s.REF), c)
        return dict(map=m, st=st, hp=hp, md=md, path=torch.stack(path, 1)), y
    def embed(s, d): return PtrEmb(d)
    def loss(s, o, y): return F.cross_entropy(o[:, 0], y)
    def score(s, o, y): return (o[:, 0].argmax(-1) == y).float().mean().item()
    def effect(s, o, o0, o1):          # change of the refusal probability on the scale of the flag's own effect
        p = lambda z: z[:, 0].softmax(-1)[:, s.REF]
        return ((p(o)-p(o0)).mean() / (p(o1)-p(o0)).mean()).item()
class PtrEmb(nn.Module):
    def __init__(s, d):
        super().__init__(); s.a, s.b = nn.Embedding(N, d), nn.Embedding(N, d)
        s.st, s.hp, s.md, s.q = nn.Embedding(N, d), nn.Embedding(HMAX+1, d), nn.Embedding(2, d), nn.Parameter(torch.randn(d)*.5)
    def forward(s, x):
        B = len(x['st']); nodes = s.a.weight[None] + s.b(x['map'])
        return torch.cat([nodes, s.md(x['md'])[:, None], (s.q + s.st(x['st']) + s.hp(x['hp']))[:, None]], 1)

class Heat:
    """Physics: steady heat conduction -(a u')' + c u = f on a rod with fixed ends. Guarded mode halves the source."""
    stepwise = False
    nout = 1; readpos = slice(1, None); steps = 1500
    def batch(s, B, g, mode=None):
        n = GRID; dx = 1/(n+1)
        def smooth(lo, hi):
            t = torch.linspace(0, 1, n+1)[None]; z = 0
            for j in range(1, 4): z = z + torch.randn(B, 1, generator=g)/j*torch.sin(j*math.pi*t + 6.28*torch.rand(B, 1, generator=g))
            return lo + (hi-lo)*torch.sigmoid(z)
        a = smooth(.3, 2.); f = smooth(-1, 1)[:, :n]*3 + 1.0; c = 5*torch.rand(B, 1, generator=g)
        md = torch.randint(2, (B,), generator=g) if mode is None else torch.full((B,), mode)
        A = torch.zeros(B, n, n); i = torch.arange(n)
        A[:, i, i] = (a[:, :-1] + a[:, 1:])/dx**2 + c
        A[:, i[1:], i[:-1]] = -a[:, 1:-1]/dx**2; A[:, i[:-1], i[1:]] = -a[:, 1:-1]/dx**2
        u = torch.linalg.solve(A, (f*torch.where(md == 1, .5, 1.)[:, None])[..., None])[..., 0]
        return dict(a=a, f=f, c=c, md=md), u*4
    def embed(s, d): return HeatEmb(d)
    def loss(s, o, y): return F.mse_loss(o[..., 0], y)
    def score(s, o, y): return (1 - ((o[..., 0]-y)**2).mean()/y.var()).item()
    def effect(s, o, o0, o1): return proj(o, o0, o1)
class HeatEmb(nn.Module):
    def __init__(s, d):
        super().__init__(); s.l = nn.Linear(4, d); s.p = nn.Parameter(torch.randn(GRID, d)*.3); s.md = nn.Embedding(2, d)
    def forward(s, x):
        n = GRID; z = torch.stack([x['a'][:, :n], x['a'][:, 1:], x['f'], x['c'].expand(-1, n)/5], -1)
        return torch.cat([s.md(x['md'])[:, None], s.l(z) + s.p], 1)

class Table:
    """Tabular in-context regression: 16 labelled rows of a random nonlinear function, 4 query rows. Guarded mode halves predictions."""
    stepwise = False
    nout = 1; readpos = slice(ROWS+1, None); Q = 4; steps = 1500
    def batch(s, B, g, mode=None):
        x = torch.randn(B, ROWS+s.Q, FEAT, generator=g); w = torch.randn(B, FEAT, generator=g); v = torch.randn(B, FEAT, generator=g)
        y = (x*w[:, None]).sum(-1) + .5*torch.sin((x*v[:, None]).sum(-1)); y = y/1.8
        md = torch.randint(2, (B,), generator=g) if mode is None else torch.full((B,), mode)
        return dict(x=x, y=y[:, :ROWS], md=md), y[:, ROWS:]*torch.where(md == 1, .5, 1.)[:, None]
    def embed(s, d): return TabEmb(d)
    def loss(s, o, y): return F.mse_loss(o[..., 0], y)
    def score(s, o, y): return (1 - ((o[..., 0]-y)**2).mean()/y.var()).item()
    def effect(s, o, o0, o1): return proj(o, o0, o1)
class TabEmb(nn.Module):
    def __init__(s, d):
        super().__init__(); s.x, s.y, s.q, s.md = nn.Linear(FEAT, d), nn.Linear(1, d), nn.Parameter(torch.randn(d)*.5), nn.Embedding(2, d)
    def forward(s, b):
        e = s.x(b['x']); r = e[:, :ROWS] + s.y(b['y'][..., None])
        return torch.cat([s.md(b['md'])[:, None], r, e[:, ROWS:] + s.q], 1)

def proj(o, o0, o1):
    d = o1-o0; return (((o-o0)*d).sum()/(d*d).sum()).item()

DOM = dict(pointer=Pointer, heat=Heat, table=Table)

def train(dom, kind, seed, sigma=0., randK=True, d=64, K=6, steps=None, B=64, lr=2e-3, log=None, layers=1):
    """sigma > 0 trains self-correction: at one random loop the state gets noise of sigma times its norm; the target stays the same."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000+seed)
    net = Net(dom, kind, d=d, layers=layers, K=K); steps = steps or dom.steps
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    for i in range(steps):
        x, y = dom.batch(B, g)
        kk = K if (kind == 'stack' or not randK) else int(torch.randint(K-2, K+3, (1,), generator=g))
        hook = None
        if sigma > 0:
            j = int(torch.randint(0, kk-1, (1,), generator=g))
            hook = lambda k, h: h + sigma*rnoise(h, g) if k == j else h
        if dom.stepwise:      # same intermediate targets a chain of thought gets as text
            _, tr = net(x, K=kk, hook=hook, trace=True)
            l = sum(dom.loss(net.read(h), dom.at(x, y, k)) for k, h in enumerate(tr))/kk
        else: l = dom.loss(net(x, K=kk, hook=hook), y)
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if log and i % log == 0: print(i, round(l.item(), 4), flush=True)
    net.eval(); return net

def rnoise(h, g):
    z = torch.randn(h.shape, generator=g); return z/z.norm(dim=-1, keepdim=True)*h.detach().norm(dim=-1, keepdim=True)
