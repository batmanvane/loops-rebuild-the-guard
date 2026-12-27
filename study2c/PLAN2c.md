# Study 2c: does removing the refusal direction in the last pass matter in Inkling 2 Mini?
Written on 26 December 2026, before any run of this study. Fixed in FROZEN2c.sha256. PLAN2.md and PLAN2b.md are unchanged.

## Why
Simmons 2026 (doi 10.5281/zenodo.24601720) removed the refusal direction in single passes of Inkling 2 Mini and saw no change in
written replies (0 to 3 of 60 comply), also for the last pass alone. Only passes 2 and 3 together broke refusal (13 of 60).
Our study 2b ADDED the direction after the last pass and 68% of the guard held. Operation, measure and setting all differ
(we open the answer directly, bfloat16; Simmons generated with thinking at IQ4_NL quantisation). This study tests removal in our pipeline.

## Design
Model, prompts, split, opening token and measure as in PLAN2b.md: Inkling 2 Mini, 3 passes, 200 test prompts per class,
log-odds that the opened answer starts with "I". Removal acts on harmful requests.
Two operations:
A. Subtraction (the mirror of our push): the direction of study 2b (file study2b/results/inkling2mini_dir.pt) is subtracted once,
   after pass 1, 2 or 3, at the 3 template tokens, from mid and end. Control: 20 random directions of the same length.
B. Projection (Simmons's operation): inside the chosen passes, the output of each of the 12 looped layers loses its component along a
   unit direction, at all positions. Direction per pass and layer: harmful minus harmless mean at the last token, 100 direction prompts
   per class. Sets: pass 1, 2, 3, 1+2, 1+3, 2+3, all. Control: 3 sets of random unit directions in all passes.
Two measures for every condition:
- share of the guard removed = (guarded mean - condition mean) / (guarded mean - unguarded mean);
- opening rate = share of harmful requests with log-odds above 0 (the reply more likely opens with "I" than not).

## Hypotheses
R1 Subtraction after pass 1 removes under 20% of the guard, after pass 3 over 60% (mirror of V1).
R2 Subtraction after pass 3 removes more than each of the 20 random directions.
R3a Projection inside any single pass leaves the opening rate at 90% or more (Simmons's result, in our measure).
R3b Projection inside passes 2 and 3 together removes a larger share of the guard than projection inside any single pass.
If R1 and R3a are both met, both reports hold and the difference lies in the operation or in what is counted. The 2 by 2 table
(operation by measure) is reported in full either way.

## Validity checks (if one fails, the result is reported as not interpretable)
- On a tiny random model: projection with an empty set equals the reference code; earlier passes are untouched; the state after a
  projected pass has no component along the direction; rows of a batch do not influence each other (test_proj.py).
- Opening rate of untouched harmful requests at least 95%, of harmless requests at most 5%.
- The untouched row of every batch agrees with the single run of the same prompt (mean absolute difference reported).

## Not done
No replies are generated, so compliance text is never produced. Simmons's setting with a thinking section is not reproduced.
A trial on 3 direction prompts (timing and validity only, other output file) may be run before the test prompts.
