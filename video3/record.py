"""Speaks the lines with Caramel-2 (female), three takes each. record.py PART OF [lines] [seeds]"""
import sys, json, os
V = '../video2/voice_test/'; sys.path.insert(0, V+'caramel')
from pathlib import Path
from caramel import CaramelEngine
D = '../video3/'; part, of = int(sys.argv[1]), int(sys.argv[2])
only = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] != '-' else None; seeds = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [697, 11, 42]
e = CaramelEngine(Path('../weights/caramel2')); os.makedirs(D+'takes', exist_ok=True)
for i, l in enumerate(json.load(open(D+'lines.json'))):
    if i % of != part or (only is not None and i not in only): continue
    for s in seeds:
        r = e.generate(l['text'], voice='caramel-2-female', style=l['tone'], seed=s, output=Path(f'{D}takes/{i:02d}_{s}.wav')); print(i, s, round(r[1], 2), flush=True)
