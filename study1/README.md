# Loops rebuild, pages remember

- `loops-rebuild-pages-remember.pdf`: the paper
- `loops-rebuild-pages-remember.mp4`, `.srt`: the narrated video and its subtitles
- `study.ipynb`: executed notebook; reproduces every small-network number and all figures from the result files, and trains one network live
- `PLAN.md`, `FROZEN.sha256`: predictions and file hashes, fixed before the runs
- `looplab.py`, `measure.py`, `cot.py`, `run.py`, `jobs.py`, `jobs.txt`: tasks, networks, training, planned measurements
- `attack.py`, `where.py`: exploratory measurements, added after seeing data
- `analyse.py`, `figs.py`: statistics and figures
- `runs/`: 88 result files (weights not included; `run.py` and `cot.py` retrain them from the seeds)
- `real/`: code and results for Ouro 1.4B and Huginn 3.5B. `models.py` expects the public weights in `/tmp/hf/`

Needs Python 3 with torch, numpy, scipy, matplotlib and jupyter. Run the notebook from inside this folder.
`attack.py` and `where.py` need the retrained weights in `runs/`.
