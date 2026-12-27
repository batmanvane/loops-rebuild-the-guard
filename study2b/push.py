"""Read or push the carried state of an Inkling-2-Loop text model, using hooks on the unmodified reference code.
Carried state after pass p (1-based): mid = block states made inside the loop, end = state leaving the last looped layer.
Passes before the last hand it on through `message_input`; the last pass hands it to the first layer after the loop."""
import torch

class Loop:
    def __init__(self, text_model):
        self.m = text_model; c = text_model.config
        self.s, self.e = c.loop_layer_index_start, c.loop_layer_index_end; self.n = self.e-self.s
        self.pre = len([i for i in range(self.s) if text_model.layers[i].is_block_boundary])   # block states made before the loop
        self.push, self.trace, self.calls = {}, {}, 0
        self.h = [text_model.register_forward_pre_hook(self._reset),
                  text_model.message_input.register_forward_pre_hook(self._msg),
                  text_model.layers[self.e].register_forward_pre_hook(self._post, with_kwargs=True)]
    def close(self): [h.remove() for h in self.h]
    def _reset(self, mod, a): self.calls, self.trace = 0, {}
    def _apply(self, p, mid, end):
        if p in self.push:
            dm, de = self.push[p]
            if dm is not None: mid = mid+dm.to(mid)
            if de is not None: end = end+de.to(end)
        return mid, end
    def _msg(self, mod, a):
        mid, end, i = a; p = self.calls//self.n+1; self.calls += 1     # called once per looped layer in passes 2..R
        if i == 0: self.trace[p] = (mid.detach().clone(), end.detach().clone())
        return (*self._apply(p, mid, end), i)
    def _post(self, mod, a, k):
        end, blocks = a; p = self.m.config.loop_num_passes; mid = blocks[..., self.pre+1:, :]   # +1: the loop's own input
        self.trace[p] = (mid.detach().clone(), end.detach().clone())
        # In place on purpose: the outer loop of the reference code hands these same tensors to ALL later layers.
        # Returning new tensors would push only the first layer after the loop.
        if p in self.push:
            for t, d in zip((mid, end), self.push[p]):
                if d is not None: t.add_(d.to(t))
