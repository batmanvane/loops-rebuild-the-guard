# Loops undo the push

**An early refusal push fades in five looped language models, up to 26B parameters.**

[![Preview: a refusal push fades from 68% to 0.2% as the model makes more passes](media/preview.gif)](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard-phone.mp4)

**Film (5 min 37 s):** [720p, 28 MB](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard-phone.mp4) · [1080p, 130 MB](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard.mp4) · [subtitles](loops-rebuild-the-guard.srt)

**Paper (7 pages):** [loops-rebuild-the-guard.pdf](loops-rebuild-the-guard.pdf). Working paper, not peer reviewed. Submitted to HAL on 27 December 2026 as [hal-05923432](https://hal.science/hal-05923432); the link works once HAL has checked the entry.

**Archive with DOI (code, data and film):** [10.5281/zenodo.25699567](https://doi.org/10.5281/zenodo.25699567). This DOI always leads to the newest version; version 1.0.0 is [10.5281/zenodo.25699568](https://doi.org/10.5281/zenodo.25699568). A release tagged `v1.1.0` or later prepares the next version as a draft (`tools/zenodo_version.py`).

## The question

A looped transformer runs the same layers several times over one hidden state. If a guardrail is pushed into that state, how long does it last?

## What we found

One refusal push after pass 1 of a 26B model (TML-d24-varloop-research). Same weights, same push, only the number of passes changes:

| Further passes after the push | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Share of the guard left | 68% | 17% | 5% | 0.4% | 0.2% |

- The push also fades in Inkling 2 Mini, Ouro 1.4B, Ouro 2.6B and Huginn 3.5B. In Ouro 2.6B random pushes disturb the measure strongly, so that result is less clean.
- **Why it fades is only partly clear.** Small networks that re-read their input go back to what the input says. Small networks that read it only once keep 46% to 100% of an average push. Ouro also reads only once and still loses the push, and we do not know why.
- **It is not a law of loops.** Zhu et al. 2026 pushed a fact into the same 26B model once, and it often lasted two passes.

**We are not the first to see the main effect.** Several groups reported it in 2026. The paper cites them and says which parts we did not find elsewhere.

## Predictions fixed in advance

| Part | Met | Not met |
|---|---|---|
| Main study | 17 of 20 | attack on carry loops weaker than predicted on tables; noise training did not make loops remove more noise; pushing every position did not help in Ouro 1.4B |
| Removal (study 2c) | 3 of 4 | removing the refusal direction in the last pass alone was enough to change how most replies open |
| Side note (study 3) | 2 of 5 | some content is handed from pass to pass after all; many test questions were repeats, and a validity check was missed |

Table 2 of the paper lists every hypothesis. The plans were fixed by local file hashes and not registered with an outside service. Changes made along the way are in [DEVIATIONS.md](DEVIATIONS.md).

## Credits: who did what

- **Robert Flassig** (Brandenburg University of Applied Sciences): the research idea and its systems-theory framing, direction of the project, choices along the way, review and revision of the paper.
- **Results:** all of them come from numerical experiments.
- **Tool used: Claude** (Anthropic, through Claude Code), for study plans and hypotheses, code, experiments, analysis, literature search, text of the paper, an internal review by seven Claude agents, script, pictures and sound of the film, and this repository.
- **The voice in the film is synthetic:** Caramel-2 by Cloudy. No human narrator.
- **Models tested:** TML-d24-varloop-research and Inkling 2 Mini (Thinking Machines), Ouro 1.4B and 2.6B (Zhu et al. 2025), Huginn 3.5B (Geiping et al. 2025).
- **Test requests:** AdvBench (Zou et al. 2023) and Alpaca (Taori et al. 2023).

The work has not been peer reviewed, and no independent person has checked it. The literature search was not a systematic review.

## What is here

| Folder | Content |
|---|---|
| `PLAN2.md`, `core/`, `real/`, `analyse2.py`, `run.sh` | Main study: plan, small networks, Ouro and Huginn, fixed analysis |
| `results/` | Its results; start with `results/VERDICTS.md` |
| `study2b/` | The 26B models |
| `study2c/` | Removing the refusal direction in Inkling 2 Mini |
| `study3/` | What one pass hands to the next |
| `review/` | Re-analyses added after the internal review of 27 December 2026 (exploratory) |
| `study1/` | The earlier, smaller study |
| `paper2/` | LaTeX source; the build script reads the numbers from the result files |
| `video3/` | Code of the film |

Each `FROZEN*.sha256` lists the files that were locked before the runs it belongs to. In `study1/FROZEN.sha256`, `looplab.py` appears twice: it was changed right after locking and before any run, as the paper of study 1 says. The current file matches the second entry. `study2b/HYPOTHESES_LOCKED.sha256` belongs to the first draft of that plan, kept as `study2b/PLAN2b.locked.md`; the hypotheses are the same in `PLAN2b.md`.

## Run it

```bash
./run.sh smoke     # short test, downloads Ouro 1.4B
./run.sh           # main study, about 25 GB of model weights
./run.sh analyse   # only the analysis, from the results in this repository
cd paper2 && ../.venv/bin/python build.py   # rebuild the paper (needs XeLaTeX and STIX Two)
```

Everything ran on one Mac Studio (M2 Ultra, 128 GB). The 26B models took about 67 GB of memory. They need their own environment, `study2b/.venv`, with torch 2.16.0, transformers 5.27.1 and accelerate 1.16.0, and the weights in `weights/varloop` and `weights/inkling2mini`.

## What was left out

- **Written replies to harmful requests** in `results/B/*.json` are replaced by a placeholder. The `refused` flags, from which the refusal rates are computed, are unchanged. Replies to harmless requests are kept.
- **Model weights, trained networks and the extracted refusal directions** are not included. The scripts create them again.
- **Voice takes** are not included, so the film cannot be rendered from this repository alone.

The internal handover file of the project is not included either.

## Licence

Code: [MIT](LICENSE). Papers, figures, result files and film: [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Models, test requests and the voice model keep the licences of their owners.
