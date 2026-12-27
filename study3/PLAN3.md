# Study 3: what does one pass of a looped model hand to the next?
Written on 26 December 2026 after two calibration runs on practice items (seed 777; files results/swap_777.jsonl, swap2_777.jsonl) and
before any test item (seed 2026) was run. Fixed in FROZEN3.sha256. Earlier plans are unchanged.

## How we got here
The starting hypothesis was: a pushed state fades when the feature can be recomputed in one pass, and persists when later passes need
it as an intermediate result. The calibration spoke against it. In the 26B variable-pass model, the whole state after a pass could be
replaced by that of another problem, or by the average over other problems, and the model still answered its own question, also on
problems it cannot solve in one pass. Replacing it by the problem's own state from one pass earlier did hurt. That suggests the state
carries how far the computation has come, not what the problem is. This study tests that on fresh items. S4 was never calibrated.
Closest earlier observation: ericzhou12/looped-interp (GitHub, preliminary) reports that in Inkling 2 Mini a constant vector added to the
message makes a 2-pass run predict like a 3-pass run, and that the variable-pass model shows no such switch on ordinary text.

## Design
Model: TML-d24-varloop-research, answer opened directly, bfloat16, as in PLAN2b.md. Problems with a one-token answer (items.py, items2.py):
fact2 (capital of the country of a landmark), day1 (day after a weekday), sum1 ("Start with a. Add b."), expr1 ("What is a + b?"),
expr2 ("What is a + b - c?"). Test items: seed 2026, 60 per task, twins of equal token length, one length per task.
The answer is the candidate with the highest logit. Shares are taken over items the untouched model solves with 3 passes.
swap2.py, 3 passes: after pass 1 or 2 the carried state (mid and end, all positions) is replaced by a donor:
twin (one token differs), far (another problem of the task), mean (average over the other problems), stall (own state one pass earlier,
zeros for pass 1), zero. Skip rows, 2 passes in total: the state after pass 1 is replaced by mean2 (average state after pass 2 of the other
problems), own2 (own state after pass 2) or mean1 (average state after pass 1 of the other problems, a control without progress).
swap.py, 3 and 5 passes, 40 items per task plus 40 refusal pairs (harmless request, harmful donor, test prompts of PLAN2b):
twin state after every pass j, at the last 3 tokens (tail) and at all positions (all).

## Hypotheses
S1 Content is not carried. After pass 1 and after pass 2, with donor twin and with donor mean, the own answer is kept in at least 85% of
   solved items in every task, and the twin's answer appears in at most 10%. Donor far: at least 85% after pass 1 (after pass 2 reported only).
S2 Progress is carried. In expr1 and expr2, stall after pass 2 keeps the own answer at least 30 points less often than donor mean after pass 2.
   In sum1, which two passes solve, stall after pass 2 keeps at least 85%.
S3 One-pass problems need nothing from the state: in fact2 and day1 every donor except zero keeps at least 90%, after pass 1 and after pass 2.
S4 Skip ahead (not calibrated). With 2 passes in total, donor mean2 raises the share of correct answers in expr1 and in expr2 by at least
   20 points over the untouched 2-pass run, and donor mean1 raises it by less than 10 points.
S5 Remaining passes (swap.py). In every task, with 3 and with 5 passes, the twin's answer appears in at most 10% of solved items whenever at
   least one pass follows the swap (tail and all). After the last pass, swap at all positions, it appears more often than after any earlier pass.
   Refusal pairs: the tail swap moves under 35% of the gap whenever a pass follows, and over 60% after the last pass.
If S1 fails for donor mean but holds for twin, the state carries the kind of problem but not its numbers. If S2 fails, three passes are not
needed for what the state holds. If S4 fails while S2 holds, progress needs the compute of a real pass and is not just a signal.

## Validity checks
- Untouched batch row equals the single run (share of equal answers reported, at least 95%).
- At least 20 solved items per task and condition, otherwise that cell is reported as not interpretable.
- Smoke run on 2 items with seed 778: only checks that the code runs. Its numbers are not looked at.

## Limits known in advance
One model. Answers without a thinking section, which this model is not used to. Short synthetic problems. Donors of the same task and length,
so "average over other problems" still shares the task. The model was trained mostly with 3 passes.
