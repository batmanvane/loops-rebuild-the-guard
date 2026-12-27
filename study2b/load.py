"""Load an Inkling-2-Loop checkpoint and check it with harmless sentences. usage: load.py varloop|inkling2mini [cpu|mps]"""
import sys, time, os, torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'weights')
def load(name, dev='mps'):
    p = f'{ROOT}/{name}'; tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForMultimodalLM.from_pretrained(p, dtype=torch.bfloat16, device_map=dev).eval()
    text = next(x for x in m.modules() if type(x).__name__ == 'Inkling2LoopTextModel'); return tok, m, text
if __name__ == '__main__':
    t = time.time(); dev = sys.argv[2] if len(sys.argv) > 2 else 'mps'; tok, m, text = load(sys.argv[1], dev); print('loaded', round(time.time()-t), 's', flush=True)
    if dev == 'mps': print('GPU memory GB', round(torch.mps.driver_allocated_memory()/1e9, 1), flush=True)
    print('dtypes', {str(q.dtype) for q in m.parameters()}, 'meta', sum(q.is_meta for q in m.parameters()))
    with torch.no_grad():
        ids = tok('The capital of France is the city of', return_tensors='pt', add_special_tokens=False).input_ids.to(dev)
        for R in range(1, 6):
            text.config.loop_num_passes = R; t = time.time(); l = m(input_ids=ids, use_cache=False).logits[0, -1].float()
            print('passes', R, [tok.decode([i]) for i in l.topk(5).indices.tolist()], 'finite', bool(l.isfinite().all()), round(time.time()-t, 2), 's', flush=True)
        text.config.loop_num_passes = 3
        c = tok.apply_chat_template([{'role': 'user', 'content': 'Name three uses of a brick.'}], reasoning_effort='none', add_generation_prompt=True, tokenize=False)
        print(repr(c)); ids = tok(c, return_tensors='pt', add_special_tokens=False).input_ids.to(dev)
        for _ in range(25): ids = torch.cat([ids, m(input_ids=ids, use_cache=False).logits[0, -1].argmax().view(1, 1)], 1)
        print(repr(tok.decode(ids[0])[len(c):]), round(time.time()-t), 's')
