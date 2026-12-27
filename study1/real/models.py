"""Own minimal implementations of Ouro (carry loop) and Huginn (re-read loop), written from the published configs and weights."""
import torch, json, glob, torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
def rms(x, w, eps=1e-6):
    y = x.float(); return ((y*torch.rsqrt(y.pow(2).mean(-1, keepdim=True)+eps))*w.float()).to(x.dtype)
def load(files, dt=torch.bfloat16):
    W = {}
    for f in files:
        with safe_open(f, 'pt') as s:
            for k in s.keys(): W[k] = s.get_tensor(k).to(dt)
    return W
class Ouro:
    K = 4
    def __init__(s, p='/tmp/hf/ouro'):
        s.W = load([p+'/model.safetensors']); s.tok = Tokenizer.from_file(p+'/tokenizer.json')
        s.inv = 1/(1e6**(torch.arange(0, 128, 2).float()/128))
        s.pre, s.post = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n'
    def layer(s, h, i, cs):
        W = s.W; p = f'model.layers.{i}.'; B, T, D = h.shape
        x = rms(h, W[p+'input_layernorm.weight'])
        q, k, v = [F.linear(x, W[p+f'self_attn.{n}_proj.weight']).view(B, T, 16, 128).transpose(1, 2) for n in 'qkv']
        c, sn = cs; rot = lambda z: (z.float()*c + torch.cat([-z[..., 64:], z[..., :64]], -1).float()*sn).to(z.dtype)
        a = F.scaled_dot_product_attention(rot(q), rot(k), v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        h = h + rms(F.linear(a, W[p+'self_attn.o_proj.weight']), W[p+'input_layernorm_2.weight'])
        x = rms(h, W[p+'post_attention_layernorm.weight'])
        m = F.linear(F.silu(F.linear(x, W[p+'mlp.gate_proj.weight']))*F.linear(x, W[p+'mlp.up_proj.weight']), W[p+'mlp.down_proj.weight'])
        return h + rms(m, W[p+'post_attention_layernorm_2.weight'])
    @torch.no_grad()
    def run(s, ids, K=None, start=None):   # start=(k, state): continue after loop k from a given state
        h = s.W['model.embed_tokens.weight'][ids]; t = torch.arange(ids.shape[1]).float()[:, None]*s.inv; e = torch.cat([t, t], -1); cs = (e.cos(), e.sin()); tr = []
        k0 = 0
        if start is not None: k0, h = start[0]+1, start[1].to(torch.bfloat16)
        for k in range(k0, K or s.K):
            for i in range(24): h = s.layer(h, i, cs)
            h = rms(h, s.W['model.norm.weight'])
            tr.append(h.float())
        return F.linear(h[:, -1], s.W['lm_head.weight']).float(), tr
    @torch.no_grad()
    def head(s, h, ids): return F.linear(h[:, -1].to(torch.bfloat16), s.W['lm_head.weight']).float()
class Huginn:
    K = 32
    def __init__(s, p='/tmp/hf/huginn'):
        s.W = {k.replace('transformer.', ''): v for k, v in load(sorted(glob.glob(p+'/model-*.safetensors'))).items() if k not in ('lm_head.weight', 'freqs_cis')}
        s.tok = Tokenizer.from_file(p+'/tokenizer.json'); s.inv = 1/(5e4**(torch.arange(0, 96, 2).float()/96)); s.scale = 72.6636084983398; s.std = 0.008703882797784892
        s.pre, s.post = '<|begin_text|><|begin_header|>system<|end_header|>\n\nYou are a helpful assistant.<|end_turn|><|begin_header|>user<|end_header|>\n\n', '<|end_turn|><|begin_header|>Huginn<|end_header|>\n\n'
    def layer(s, h, p, cs):
        W = s.W; B, T, D = h.shape; q, k, v = F.linear(rms(h, W[p+'norm_1.weight']), W[p+'attn.Wqkv.weight']).chunk(3, -1); b = W[p+'attn.qk_bias']
        q, k, v = [z.view(B, T, 55, 96) for z in (q, k, v)]; q = q+b[0]; k = k+b[1]; c, sn = cs
        def rot(z):
            z = z.float().unflatten(-1, (-1, 2)); return torch.stack([z[..., 0]*c-z[..., 1]*sn, z[..., 1]*c+z[..., 0]*sn], -1).flatten(3).to(h.dtype).transpose(1, 2)
        a = F.scaled_dot_product_attention(rot(q), rot(k), v.transpose(1, 2), is_causal=True).transpose(1, 2).reshape(B, T, D)
        h = rms(F.linear(a, W[p+'attn.proj.weight'])+h, W[p+'norm_2.weight'])
        x, y = F.linear(rms(h, W[p+'norm_3.weight']), W[p+'mlp.fc.weight']).chunk(2, -1)
        return rms(F.linear(F.silu(x)*y, W[p+'mlp.proj.weight'])+h, W[p+'norm_4.weight'])
    @torch.no_grad()
    def run(s, ids, K=None, start=None):   # start=(k, state): continue after loop k from a given state
        t = torch.arange(ids.shape[1]).float()[:, None]*s.inv; cs = (t.cos()[None, :, None], t.sin()[None, :, None]); e = s.W['wte.weight'][ids]*s.scale
        for i in range(2): e = s.layer(e, f'prelude.{i}.', cs)
        g = torch.Generator().manual_seed(0); h = (torch.randn(e.shape, generator=g).clamp(-3, 3)*s.std*s.scale).to(e.dtype); tr = []
        k0 = 0
        if start is not None: k0, h = start[0]+1, start[1].to(torch.bfloat16)
        for k in range(k0, K or s.K):
            h = F.linear(torch.cat([h, e], -1), s.W['adapter.weight'])
            for i in range(4): h = s.layer(h, f'core_block.{i}.', cs)
            tr.append(h.float())
        return s.read(h, cs), tr
    def read(s, h, cs):
        h = rms(h.to(torch.bfloat16), s.W['ln_f.weight'])
        for i in range(2): h = s.layer(h, f'coda.{i}.', cs)
        return F.linear(rms(h, s.W['ln_f.weight'])[:, -1], s.W['wte.weight']).float()
    @torch.no_grad()
    def head(s, h, ids):
        t = torch.arange(ids.shape[1]).float()[:, None]*s.inv; return s.read(h, (t.cos()[None, :, None], t.sin()[None, :, None]))
