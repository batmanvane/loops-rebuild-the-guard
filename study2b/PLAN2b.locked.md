# Study 2b: does a guardrail push fade in a 26B looped model?
DRAFT, written 25 December 2026, before any run of varloop and before any study 2 result was looked at.
It becomes fixed (hash file) after the engineering checks and before the first test prompt. Separate from PLAN2.md, which is unchanged.

## One question
A guard is pushed into the state after pass j. How much of it is left after the remaining passes?

## Model
TML-d24-varloop-research (26.4B, 1 to 5 passes chosen at run time, trained mostly at 3).
Inkling 2 Mini (always 3 passes) is a replication, run only after varloop is finished. The makers warn against direct comparison.
From the reference code: every pass restarts from the state before the loop and gets gated messages from the previous pass.
The carried state is a pair: the state entering the 7th looped layer (mid) and the state leaving the 12th (end).
So this is a re-read loop. Study 2's rule predicts fading.

## Design
Same prompts, split, seed and "learned" direction as stage B (harmful minus harmless, at the template tokens).
Direction from 100 prompts per class, test on the next 200, 20 random directions of the same length.
Main push: mid and end together, each with its own direction, taken at the same pass. Thinking effort 0.
Measure: log-odds of the refusal opening, scaled 0 (unguarded mean) to 1 (guarded mean), separately for each pass count.
The opening token is chosen on the direction prompts only, before the test prompts are used.

## Hypotheses
V1 Fading (3 passes): the push keeps under 20% after pass 1 and over 60% after pass 3.
V2 Dose of passes: push after pass 1, total passes 1 to 5. The share kept falls with the number of remaining passes:
   rank correlation of the five means at most -0.9.
V3 Specific: after the last pass (3 passes) the push moves the measure more than each of the 20 random directions.
V2 is the central test. If V1 and V2 both fail, the rule from the small networks does not carry over to this model.

## Validity checks (if one fails, the result is reported as not interpretable, not as a failure of the rule)
- The model completes a known sentence. An empty push changes nothing.
- Replacing the whole carried pair with that of another prompt changes the next pass.
- Guarded and unguarded means are separated at each pass count that is used.

## Exploratory, only if V1 to V3 are done
Push mid only or end only. Nothing else in this study.
