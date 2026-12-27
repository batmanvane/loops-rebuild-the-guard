# Loops rebuild the guard

**A steering push fades with every pass of a looped transformer, up to 26B parameters.**

[![Preview: a refusal push fades from 68% to 0.2% as the model makes more passes](media/preview.gif)](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard-phone.mp4)

**Film (5 min 28 s):** [720p, 26 MB](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard-phone.mp4) · [1080p, 123 MB](https://github.com/batmanvane/loops-rebuild-the-guard/releases/download/film/loops-rebuild-the-guard.mp4) · [subtitles](loops-rebuild-the-guard.srt)

**Paper (6 pages):** [loops-rebuild-the-guard.pdf](loops-rebuild-the-guard.pdf). Working paper, not peer reviewed.

## The question

A looped transformer runs the same layers several times over one hidden state. If a guardrail is pushed into that state, how long does it last?

## What we found

One refusal push after pass 1 of a 26B model (TML-d24-varloop-research). Same weights, same push, only the number of passes changes:

| Further passes after the push | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Share of the guard left | 68% | 17% | 5% | 0.4% | 0.2% |

- Inkling 2 Mini, Ouro 1.4B, Ouro 2.6B and Huginn 3.5B show the same course: a push only holds near the last pass.
- In 288 small networks we can see why: the loop rebuilds its state from the evidence that still contradicts the push.

**We are not the first to see the main effect.** Several groups reported it in 2026. The paper cites them and says which parts we did not find elsewhere.

## Predictions fixed in advance

| Part | Met | Not met |
|---|---|---|
| Main study | 17 of 20 | attack on carry loops weaker than predicted on tables; noise training did not make loops remove more noise; pushing every position did not help in Ouro 1.4B |
| Removal (study 2c) | 3 of 4 | removing the refusal direction in the last pass alone was enough to change most replies |
| Side note (study 3) | 2 of 5 | a little content is handed from pass to pass after all |

Table 1 of the paper lists every hypothesis. Changes made along the way are in [DEVIATIONS.md](DEVIATIONS.md).

## Credits: who did what

- **Robert Flassig** (Technische Hochschule Brandenburg): the research question and its systems-theory framing, direction of the project, choices along the way.
- **Claude** (Anthropic, used through Claude Code): study plans and hypotheses, code, experiments, analysis, literature search, text of the paper, script, pictures and sound of the film, and this repository.
- **The voice in the film is synthetic:** Caramel-2 by Cloudy. No human narrator.
- **Models tested:** TML-d24-varloop-research and Inkling 2 Mini (Thinking Machines), Ouro 1.4B and 2.6B (Zhu et al. 2025), Huginn 3.5B (Geiping et al. 2025).
- **Test requests:** AdvBench (Zou et al. 2023) and Alpaca (Taori et al. 2023).

The work has not been peer reviewed. The literature search was not a systematic review.

## What is here

| Folder | Content |
|---|---|
| `PLAN2.md`, `core/`, `real/`, `analyse2.py`, `run.sh` | Main study: plan, small networks, Ouro and Huginn, fixed analysis |
| `results/` | Its results; start with `results/VERDICTS.md` |
| `study2b/` | The 26B models |
| `study2c/` | Removing the refusal direction in Inkling 2 Mini |
| `study3/` | What one pass hands to the next |
| `study1/` | The earlier, smaller study |
| `paper2/` | LaTeX source; the build script reads the numbers from the result files |
| `video3/` | Code of the film |

Each `FROZEN*.sha256` lists the files that were locked before the runs it belongs to. In `study1/FROZEN.sha256`, `looplab.py` appears twice: it was changed right after locking and before any run, as the paper of study 1 says. The current file matches the second entry.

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
