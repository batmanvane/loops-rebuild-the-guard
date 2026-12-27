"""Transcribe every take, choose the one closest to the script; on a tie the one with the most typical length."""
import json, glob, re, difflib, numpy as np, soundfile as sf, mlx_whisper
from num2words import num2words
L = json.load(open('../video3/lines.json')); out = []
def norm(t):
    t = re.sub(r'(\d+)%', r'\1 percent', t.lower()); t = re.sub(r'\d+', lambda m: num2words(int(m.group())), t).replace('-', ' ').replace('okay', 'ok')
    return [w for w in re.sub(r"[^a-z' ]", ' ', t).split() if w not in ('um', 'so', 'uh')]
for i, l in enumerate(L):
    c = []
    for f in sorted(glob.glob(f'../video3/takes/{i:02d}_*.wav')):
        t = mlx_whisper.transcribe(f, path_or_hf_repo='mlx-community/whisper-large-v3-turbo', language='en')['text'].strip()
        c.append((round(1-difflib.SequenceMatcher(None, norm(l['text']), norm(t)).ratio(), 3), sf.info(f).duration, f, t))
    med = np.median([x[1] for x in c]); b = min(c, key=lambda x: (x[0], abs(x[1]-med))); out.append(dict(l, file=b[2], dur=b[1], err=b[0], heard=b[3]))
    print(i, b[0], round(b[1], 1), [x[0] for x in c], '' if b[0] == 0 else 'HEARD: '+b[3], flush=True)
json.dump(out, open('../video3/picked.json', 'w'), indent=1); print('total speech', round(sum(x['dur'] for x in out), 1), 'with pauses', round(sum(x['dur']+x['pause'] for x in out), 1))
