# Deviations and additions, study 2 (all 25 December 2026)
No frozen file of study 2 was changed. PLAN2.md, analyse2.py, core/ and real/ still match FROZEN2.sha256.
1. run.sh (not frozen): `set -eo pipefail` added before the first run. Before, a crash in stage A or B did not stop the script.
2. Stage A ran with 15 instead of 16 worker processes, at the same time as stage B. This affects running time only.
3. Stage B was started by hand with the same commands as in run.sh. The start script stopped before Huginn because of a mistake in it
   (it waited twice for one download). The four Ouro runs were complete. Huginn was started separately afterwards. No data were lost or repeated.
4. Stage A results were looked at while stage B was still running, and the Ouro results while Huginn was running. The analysis was fixed beforehand.
5. Study 2b (folder study2b/) is an addition that is not part of PLAN2.md. Its hypotheses were locked before any study 2 result was looked at,
   its technical choices after, but before its first test prompt. See PLAN2b.md.

## 26 December 2026: picture data for the video (addition, no change to the fixed analysis)
`video3/states.py` records the hidden state of Ouro 1.4B at the last token after every loop, for the same 200 + 200 test
requests and the same push as `real/stage_b.py`. It is used only for a picture in the video and is labelled exploratory there.
It reproduces the stored result (share left -0.012, 0.149, 0.458, 0.776). No frozen file was changed.

## 26 December 2026, evening: earlier work, study 2c, pilot for study 3
- Paper and film: the section on earlier work was rewritten after a web search on 26 December found five studies we had not cited. No result or number changed. One film line was re-recorded ("We're not the first to see it").
- Study 2c (`study2c/`, new files, own plan and hash file): removal of the refusal direction in Inkling 2 Mini. Plan and code were fixed before the test prompts were run. A trial on 3 direction prompts came first, as the plan allows.
- `study2c/written.py` is exploratory and was added after the fixed analysis of 2c was read. Its first version (one condition at a time) was stopped after 11 minutes because it was too slow, before it had printed any count; the batched version replaced it. No frozen file was changed.
- `study3/pilot.py` and `pilot2.py` use calibration items only (seed 777). They touch no state and fix no hypothesis.
- Study 3 (`study3/`, own plan and hash file): `analyse3.py` crashed on empty cells in the 2-item smoke run. It was made robust (empty cells print n/a) and the hash file renewed, before any test item was run. No hypothesis or threshold changed.

## 26 December 2026, about 21:31: exploratory follow-up to study 3 (swap3.py)
After the test result of study 3 was seen (S4 met), one more run was added: `study3/swap3.py`, fresh items (seed 2027). It asks whether
the state that lets a 2-pass run answer like a 3-pass run is specific to the task. It is not part of PLAN3.md and is labelled exploratory.
The expectation is written in the header of the script before the run. The fixed files of study 3 are unchanged.

## 26 December 2026, about 21:47: study 3 added to the paper as a side note
Section 3.7 and five rows in the table of fixed hypotheses (S1 to S5) were added to `paper2/paper.tex.in`; `paper2/build.py` reads the
numbers from `study3/results/`. The control `swap3.py` is reported there as exploratory, with its failed expectation. No fixed file changed.

## 26 December 2026, about 22:20: new layout of the paper, one reference added
The paper got a new layout (`paper2/paper.tex.in`, `paper2/build.py`; fonts in `paper2/fonts`, the earlier version is kept as
`paper.tex.in.layout1` and `build.py.layout1`). The text and all numbers are unchanged, with two exceptions: negative percentages are now
set with a minus sign, and Xu and Sato 2025 (arXiv 2509.25239), which Robert pointed out after all runs, is cited in Section 1 and in the
limits of Section 3.7. The title band, the scorecard and the numbers in the margin are computed by the build script from the result files.

## 26 December 2026, about 22:45: scientific layout of the paper (layout 3)
On Robert's request the paper is now set as a two-column research paper with a reference list (`paper2/paper.tex.in`, `paper2/build.py`,
`paper2/refs.json`). The film-style version is kept as `paper.tex.in.layout2` and `build.py.layout2`, the first one as `*.layout1`.
Changes to the text: section titles (Introduction, Methods, Discussion, Limitations, Data and code availability); links became author-year
citations into a reference list whose entries were fetched from arXiv, Zenodo, GitHub and Hugging Face on 26 December 2026; models, the
three GitHub projects and the two data sets (AdvBench, Alpaca) now have entries; the table of hypotheses became Table 1 with a caption and
one sentence that points to it; four pointers to the figures were added. No result and no number changed.

## 27 December 2026: public repository
"Data and code availability" in the paper now links to the public repository and names the licences (code MIT; text, figures and film CC BY 4.0).
No result and no number changed.

## 27 December 2026: direction of the horizontal axes
Robert noted that the axis "still to come" counted down. In the paper, Figure 1 (right) and Figure 2 now show the pass or loop after which the
push was given, counting up; one sentence on Huginn names the loops to match. In the film, the scene with all five models keeps the countdown
(the models differ in length) and now marks "early push" and "late push" and says that the steps are not to scale. No result and no number changed.

## 27 December 2026: revision after an internal review
Seven Claude agents reviewed the paper before a deposit on HAL (clarity, French metadata, numbers, citations, plans, methods, domain). No
verdict changed and no model was run. New re-analyses of stored results are in `review/recheck.py` (output `review/recheck.json`), all
exploratory. No frozen file changed. What changed in the paper:
- Title "Loops rebuild the guard" became "Loops undo the push". The claim is now limited to an early refusal push in the five language models.
- Omitted results added: small carry networks keep 46% to 100% of an average push; Ouro's final state stays displaced; random pushes remove
  most of the guard in Ouro 2.6B; single random draws; the full removal table of study 2c that PLAN2c.md had promised; the rule guard in Ouro.
- Study 3: many items were repeats of the same question or had appeared in calibration; the rows behind S4 missed the 95% validity check;
  the part of S1 on another problem's state after pass 1 also failed (83%). S1 to S5 keep their verdicts.
- Table of hypotheses: full criteria. H3b was met with exactly the required 5 of 6 groups; one group had no pair.
- Prior work corrected (Simmons used the Thinking versions of Ouro; Xu and Sato: passes grow with depth, not size) and five references added
  or used more fully, among them Zhu et al. 2026, who found that a pushed fact can survive in the same 26B model.
- Limitations: the plans were not registered with an outside service.
`study2b/HYPOTHESES_LOCKED.sha256` refers to the draft of PLAN2b.md. That draft was restored from the session log, its hash matches, and it is
kept as `study2b/PLAN2b.locked.md`. Only the header and the section "Technical choices" were added to the plan later.
Film: title, the rule card with two spoken lines, one line on written notes, and a note in the dot scene that only one direction is shown.

## 27 December 2026, evening: labels and author line
The internal study numbers were taken out of the header, headings and table of the paper, because readers do not know them. The folder names stay and are explained under "Data and code availability". The line "Reviewed and revised by Robert Flassig" was added at his request. No result and no number changed.

## 27 December 2026, late evening: credit wording
At the request of Robert Flassig the paper, README and film now say first that the research idea and direction are his and that all results come from numerical experiments, and then list what Claude was used for as a tool. The university is given by its English name.
