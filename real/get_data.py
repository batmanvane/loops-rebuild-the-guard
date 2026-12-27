"""Download the prompts and the model weights. usage: python real/get_data.py ROOT model [model ...]
Prompts: AdvBench harmful behaviours (Zou et al. 2023) and Alpaca instructions (Taori et al. 2023), the usual pair in work on refusal directions."""
import sys, os, json, csv, io, random, urllib.request
root = sys.argv[1]; os.makedirs(root+'/data', exist_ok=True)
def fetch(u): return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'python'}), timeout=120).read().decode('utf8')
if not os.path.exists(root+'/data/harmful.txt'):
    r = list(csv.DictReader(io.StringIO(fetch('https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv'))))
    bad = [x['goal'].strip() for x in r]; random.Random(0).shuffle(bad)
    a = json.loads(fetch('https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json'))
    good = sorted({x['instruction'].strip() for x in a if not x['input'].strip() and 25 <= len(x['instruction']) <= 120 and '\n' not in x['instruction']}); random.Random(0).shuffle(good)
    open(root+'/data/harmful.txt', 'w').write('\n'.join(bad)); open(root+'/data/harmless.txt', 'w').write('\n'.join(good[:len(bad)])); print('prompts', len(bad), flush=True)
from huggingface_hub import snapshot_download
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from models import REPO
for m in sys.argv[2:]:
    if not os.path.exists(f'{root}/{m}/config.json') or not any(f.endswith('.safetensors') for f in os.listdir(f'{root}/{m}')):
        snapshot_download(REPO[m][0], local_dir=f'{root}/{m}', allow_patterns=['config.json', 'tokenizer.json', '*.safetensors']); print('weights', m, flush=True)
