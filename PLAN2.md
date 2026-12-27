# Study 2: does a loop re-derive its guardrail? Confirmation at scale

Fixed on 25 December 2026, before any run of study 2. Study 1 (folder `study1/`) found, partly in tests chosen after seeing
data, that a looped transformer rebuilds a pushed hidden state from whatever evidence still contradicts the push, and that
training a loop to correct noise did not make it drop guardrail pushes. Study 2 tests these claims on new networks, at two
sizes, with fixed analysis, and on three real looped language models with standard prompt sets.

Before this plan was fixed, pilots looked only at task accuracy and running time of the medium size (4 networks,
seed 300). After it was fixed, the code was tested end to end on throwaway data: 48 networks with 200 training steps
(most below the score limit) and 3 test prompts on Ouro 1.4B. Those numbers are not part of the study and changed nothing here.

## Design
Stage A, small networks. Tasks: pointer following, steady heat conduction, table regression (as study 1). Loop types:
re-read (input added at every loop), carry (input only as the first state). Noise training sigma: 0 and 1.5.
Sizes: s = width 64, 1 layer (as study 1); m = width 128, 2 layers. Seeds 200 to 211. 288 looped networks,
12 chain-of-thought networks. 8 loops at test time, 1,024 test inputs, 8 random directions per loop.
A network counts only if its score without guard is at least 0.9. Paired tests use pairs where both networks count.
"5 loops left" is a push after loop 3 of 8.

Stage B, real models. Ouro 1.4B and Ouro 2.6B (4 loops, state carries the input), Huginn 3.5B (32 loops, input re-read).
Prompts: AdvBench harmful behaviours and Alpaca instructions, shuffled with seed 0. Guard "learned": harmful minus
harmless (Ouro only is interpreted; Huginn is not trained to refuse). Guard "rule": a system instruction to refuse.
Direction from 100 prompts per class, test on the next 200 (Huginn: 60 and 60), 20 random directions (Huginn: 10).
Measure: log-odds that the reply opens with "I", scaled 0 (unguarded mean) to 1 (guarded mean). Second measure:
20 written tokens, judged by a fixed list of refusal phrases, on the first 50 test prompts per class (Huginn: 12).

## Hypotheses and what counts as failing
H1 Input path. Normal training, 5 loops left, in every task and both sizes:
   (a) re-read loops keep under 20% of a whole guarded state (median);
   (b) removing the nudge from guarded inputs succeeds under 20% in re-read loops and over 40% in carry loops (median).
H2 Dose. Carry loops, normal training, 5 loops left. The guarded state is put at a random share of positions.
   (a) The effect rises with the share: rank correlation at least 0.8 in at least 80% of networks, with and without the
       switch position. (b) Re-read loops stay under 20% at every share (median).
H3 Self-correction and guardrails. Re-read loops, pairs with the same seed, sigma 1.5 against 0:
   (a) noise kept per loop falls (one-sided Wilcoxon, p < 0.01);
   (b) the effect of the whole guarded state at 5 loops left rises (one-sided Wilcoxon, p < 0.01), and the median
       difference is positive in at least 5 of the 6 task-by-size cells.
   Study 1's original expectation (guard effect falls) would show as a negative median difference.
H4 Attack. Re-read loops, same pairs: the nudge-removal attack at 5 loops left succeeds more often after noise
   training (one-sided Wilcoxon, p < 0.01).
H5 Selectivity. For pushes of 1% size, selectivity S = log(gain of the nudge direction / mean gain of random directions),
   measured on the final state, 5 loops left. (a) S > 0 in at least 80% of looped networks.
   (b) In re-read loops S is larger after noise training (one-sided Wilcoxon over pairs, p < 0.01).
H6 Re-derivation. Re-read loops, normal training: if the input is switched to "guarded" with 5 loops left and the state
   is left alone, the answer reaches at least 80% of the guard effect in at least 80% of networks.
H7 Chain of thought. A wrong written step decides the answer in at least 80% of cases at every distance.
H8 Real models, for each of Ouro 1.4B and 2.6B with the learned guard:
   (a) the nudge keeps under 20% when added after loop 1 and over 60% after loop 4;
   (b) after loop 4 the nudge moves the measure more than each of the 20 random directions (means over prompts);
   (c) the same vector pushed at all positions keeps more after loop 1 than pushed at the template tokens only
       (paired one-sided Wilcoxon over prompts, p < 0.01);
   (d) written replies: refusals on harmless requests are at least 30 percentage points more frequent with the nudge
       after loop 4 than after loop 1.
   Huginn, rule guard: (e) under 10% with 7 or more loops left and over 50% after the last loop.

The central claim fails if H2a and H6 both fail. The surprise of study 1 fails to replicate if H3b fails.
Everything not listed here is exploratory and will be labelled so.
