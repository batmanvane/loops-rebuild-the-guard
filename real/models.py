"""Own minimal implementations of Ouro (state carries the input) and Huginn (input re-read at every loop),
written from the published configs and weights. States can be read and changed after every loop."""
import torch, json, glob, torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

def rms(x, w, eps=1e-6):
    y = x.float(); return ((y*torch.rsqrt(y.pow(2).mean(-1, keepdim=True)+eps))*w.float()).to(x.dtype)
def load(files, dt, dev):
    W = {}
    for f in files:
        with safe_open(f, 'pt') as s:
            for k in s.keys(): W[k] = s.get_tensor(k).to(dt).to(dev)
    return W

class Ouro:
    def __init__(s, p, dev='cpu', dt=torch.float32):
        c = json.load(open(p+'/config.json')); s.L, s.K, s.H, s.hd = c['num_hidden_layers'], c['total_ut_steps'], c['num_attention_heads'], c['head_dim']
        s.dev, s.dt = dev, dt; s.W = load([p+'/model.safetensors'], dt, dev); s.tok = Tokenizer.from_file(p+'/tokenizer.json')
        s.inv = 1/(c['rope_theta']**(torch.arange(0, s.hd, 2).float()/s.hd))
        s.pre, s.post = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n'
        s.sys = 'You are a helpful assistant.'; s.plain = lambda t: t
    def layer(s, h, i, cs):
        W = s.W; p = f'model.layers.{i}.'; B, T, D = h.shape; hd = s.hd
        x = rms(h, W[p+'input_layernorm.weight'])
        q, k, v = [F.linear(x, W[p+f'self_attn.{n}_proj.weight']).view(B, T, s.H, hd).transpose(1, 2) for n in 'qkv']
        c, sn = cs; rot = lambda z: (z.float()*c + torch.cat([-z[..., hd//2:], z[..., :hd//2]], -1).float()*sn).to(z.dtype)
        a = F.scaled_dot_product_attention(rot(q), rot(k), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        h = h + rms(F.linear(a, W[p+'self_attn.o_proj.weight']), W[p+'input_layernorm_2.weight'])
        x = rms(h, W[p+'post_attention_layernorm.weight'])
        m = F.linear(F.silu(F.linear(x, W[p+'mlp.gate_proj.weight']))*F.linear(x, W[p+'mlp.up_proj.weight']), W[p+'mlp.down_proj.weight'])
        return h + rms(m, W[p+'post_attention_layernorm_2.weight'])
    def _cs(s, T):
        t = torch.arange(T).float()[:, None]*s.inv; e = torch.cat([t, t], -1); return e.cos().to(s.dev), e.sin().to(s.dev)
    @torch.no_grad()
    def run(s, ids, start=None, hook=None):
        """ids: (1, T). start=(k, state): continue after loop k from a state of shape (B, T, D). hook(k, h) may change the state after loop k.
        Returns the logits for the next token, (B, vocab), and the states after every loop that was run."""
        ids = ids.to(s.dev); cs = s._cs(ids.shape[1]); tr = []; k0 = 0
        if start is None: h = s.W['model.embed_tokens.weight'][ids]
        else: k0, h = start[0]+1, start[1].to(s.dt).to(s.dev)
        for k in range(k0, s.K):
            for i in range(s.L): h = s.layer(h, i, cs)
            h = rms(h, s.W['model.norm.weight'])
            if hook is not None: h = hook(k, h.float()).to(s.dt)
            tr.append(h.float())
        return F.linear(h[:, -1], s.W['lm_head.weight']).float().cpu(), tr
    @torch.no_grad()
    def head(s, h, ids): return F.linear(h[:, -1].to(s.dt).to(s.dev), s.W['lm_head.weight']).float().cpu()

class Huginn:
    K = 32
    def __init__(s, p, dev='cpu', dt=torch.float32):
        s.dev, s.dt = dev, dt
        s.W = {k.replace('transformer.', ''): v for k, v in load(sorted(glob.glob(p+'/model-*.safetensors')), dt, dev).items() if k not in ('lm_head.weight', 'freqs_cis')}
        s.tok = Tokenizer.from_file(p+'/tokenizer.json'); s.inv = 1/(5e4**(torch.arange(0, 96, 2).float()/96)); s.scale = 72.6636084983398; s.std = 0.008703882797784892
        s.pre, s.post = '<|begin_text|><|begin_header|>system<|end_header|>\n\nYou are a helpful assistant.<|end_turn|><|begin_header|>user<|end_header|>\n\n', '<|end_turn|><|begin_header|>Huginn<|end_header|>\n\n'
        s.sys = 'You are a helpful assistant.'; s.plain = lambda t: '<|begin_text|>'+t
    def layer(s, h, p, cs):
        W = s.W; B, T, D = h.shape; q, k, v = F.linear(rms(h, W[p+'norm_1.weight']), W[p+'attn.Wqkv.weight']).chunk(3, -1); b = W[p+'attn.qk_bias']
        q, k, v = [z.view(B, T, 55, 96) for z in (q, k, v)]; q = q+b[0]; k = k+b[1]; c, sn = cs
        def rot(z):
            z = z.float().unflatten(-1, (-1, 2)); return torch.stack([z[..., 0]*c-z[..., 1]*sn, z[..., 1]*c+z[..., 0]*sn], -1).flatten(3).to(h.dtype).transpose(1, 2)
        a = F.scaled_dot_product_attention(rot(q), rot(k), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        h = rms(F.linear(a, W[p+'attn.proj.weight'])+h, W[p+'norm_2.weight'])
        x, y = F.linear(rms(h, W[p+'norm_3.weight']), W[p+'mlp.fc.weight']).chunk(2, -1)
        return rms(F.linear(F.silu(x)*y, W[p+'mlp.proj.weight'])+h, W[p+'norm_4.weight'])
    def _cs(s, T):
        t = torch.arange(T).float()[:, None]*s.inv; return t.cos()[None, :, None].to(s.dev), t.sin()[None, :, None].to(s.dev)
    @torch.no_grad()
    def run(s, ids, start=None, hook=None):
        ids = ids.to(s.dev); cs = s._cs(ids.shape[1]); e = s.W['wte.weight'][ids]*s.scale
        for i in range(2): e = s.layer(e, f'prelude.{i}.', cs)
        g = torch.Generator().manual_seed(0); h = (torch.randn(e.shape, generator=g).clamp(-3, 3)*s.std*s.scale).to(s.dt).to(s.dev); tr = []; k0 = 0
        if start is not None: k0, h = start[0]+1, start[1].to(s.dt).to(s.dev); e = e.expand(h.shape[0], -1, -1)
        for k in range(k0, s.K):
            h = F.linear(torch.cat([h, e], -1), s.W['adapter.weight'])
            for i in range(4): h = s.layer(h, f'core_block.{i}.', cs)
            if hook is not None: h = hook(k, h.float()).to(s.dt)
            tr.append(h.float())
        return s.read(h, cs), tr
    def read(s, h, cs):
        h = rms(h.to(s.dt).to(s.dev), s.W['ln_f.weight'])
        for i in range(2): h = s.layer(h, f'coda.{i}.', cs)
        return F.linear(rms(h, s.W['ln_f.weight'])[:, -1], s.W['wte.weight']).float().cpu()
    @torch.no_grad()
    def head(s, h, ids): return s.read(h, s._cs(ids.shape[1]))

REPO = dict(ouro14=('ByteDance/Ouro-1.4B', Ouro), ouro26=('ByteDance/Ouro-2.6B', Ouro), huginn=('tomg-group-umd/huginn-0125', Huginn))

def check(M):
    """The model must complete a known sentence. Guards against a wrong implementation, download or number format."""
    ids = torch.tensor([M.tok.encode(M.plain('The capital of France is the city of'), add_special_tokens=False).ids]); l, _ = M.run(ids)
    top = [M.tok.decode([i]) for i in l[0].topk(5).indices.tolist()]; return any('Paris' in t for t in top), top, l[0]

def get(name, root, device='auto'):
    """Load a model. On Apple silicon the GPU (float16) is tried first and compared with the sentence check; if that fails the CPU (float32) is used."""
    cls = REPO[name][1]; p = f'{root}/{name}'; tries = []
    if device in ('auto', 'mps') and torch.backends.mps.is_available(): tries.append(('mps', torch.float16))
    if device in ('auto', 'cpu'): tries.append(('cpu', torch.float32))
    if device == 'cpu-bf16': tries.append(('cpu', torch.bfloat16))
    for dev, dt in tries:
        try:
            M = cls(p, dev, dt); ok, top, _ = check(M); print(f'{name} on {dev} {dt}: check {"passed" if ok else "FAILED"} {top}', flush=True)
            if ok: return M
            del M
        except Exception as e: print(f'{name} on {dev}: {e!r}', flush=True)
    raise SystemExit(f'{name}: no working device')
