"""Project a direction out of the looped layers of an Inkling-2-Loop text model, inside chosen passes, row by row. Hooks only."""
import torch

class Proj:
    def __init__(self, text_model):
        self.m = text_model; c = text_model.config; self.s, self.e = c.loop_layer_index_start, c.loop_layer_index_end
        self.p, self.d, self.mask, self.rec = 0, None, None, None            # d: (rows, passes, layers, D) unit vectors, mask: (rows, passes)
        self.h = [text_model.register_forward_pre_hook(self._reset), text_model.layers[self.s].register_forward_pre_hook(self._pass)]
        self.h += [text_model.layers[i].register_forward_hook(lambda mod, a, o, l=i-self.s: self._out(l, o)) for i in range(self.s, self.e)]
    def close(self): [h.remove() for h in self.h]
    def _reset(self, mod, a):
        self.p = 0
        if self.rec is not None: self.rec = {}
    def _pass(self, mod, a): self.p += 1                                       # the first looped layer runs once per pass
    def _out(self, l, o):
        p = self.p
        if self.rec is not None: self.rec[(p, l)] = o[:, -1].detach().float().cpu()
        if self.d is None or not bool(self.mask[:, p-1].any()): return None
        x = o.float(); d = self.d[:, p-1, l].to(x); k = self.mask[:, p-1].to(x)
        return (x-k[:, None, None]*(x@d[:, :, None])*d[:, None, :]).to(o.dtype)
