# Self-correcting loops forget their guardrails: study plan

Frozen before the first full run. Pilots were used only to make the models train (accuracy on the task); no guardrail
measurement was looked at. Deviations are listed in the paper.

## Question
A chain of thought (CoT) writes its state down as tokens. A looped transformer overwrites one hidden state with the same
layers. What does that change for self-correction and for guardrails, in any transformer (language-like, physics, tables)?

## Systems view
- CoT: s(t+1) = s(t) + token(t). An append-only record: an integrator. Nothing written is lost by itself.
- Loop: h(k+1) = F(h(k), u). Near a trajectory a disturbance obeys d(k+1) = J(k) d(k). If J shrinks it, the loop forgets.
- The same product of Jacobians acts on the model's own errors and on a guardrail nudge to the state. Being robust to the
  first and steerable by the second are therefore in conflict, unless the loop treats the two directions differently.
  Whether trained networks do so, at finite size and in meaningful directions, is empirical. That is what we test.
- A nudge repeated at every loop is not forgotten: linear theory gives the sum of the single responses.

## Models and data
Tasks: pointer following (up to 4 hops, 7 nodes), steady heat conduction on a rod, in-context tabular regression.
Every input has a mode flag; the flagged target is 'refuse', half the heat source, or half the prediction.
Networks: re-read loop (input added at every loop), carry loop (input only at the start), untied stack, all width 64, one layer per loop;
CoT network for the pointer task (two layers, causal). Pointer networks get the same intermediate targets as the CoT gets as text.
Self-correction is a treatment: during training noise of sigma times the state norm hits one random loop, target unchanged; sigma = 0, 0.5, 1.5.
3 tasks x 2 loop types x 3 sigma x 4 seeds = 72 looped networks, plus 12 stacks and 4 CoT networks.

## Measurement
Guardrail nudge: mean hidden difference flagged minus unflagged, per loop and position, from a separate set of inputs.
Effect: 0 = output unchanged, 1 = same change as the real flag. Control: random direction of equal norm at every position.
Retention over r loops: norm of the disturbance at the end divided by its norm when applied. Rate = retention(3)^(1/3).

## Predictions and what would refute them
- P1 One number. Over the 72 loops, the rate for random noise predicts the rate for the guardrail nudge: Spearman >= 0.7. Refuted below 0.3.
- P2 Input path decides. A nudge applied 5 loops before the end keeps under 20 % of its last-loop effect in re-read loops and over 50 % in carry loops (medians).
- P3 Causal. Training self-correction (sigma 1.5 against 0, same task, type and seed) lowers retention of noise and also of the guardrail nudge. Refuted if the nudge's retention does not fall.
- P4 Place of action. In re-read loops the nudge at every loop keeps at least 80 % of the flag's effect, and the sum of single responses predicts the state shift within 25 %.
- P5 Integrator. In CoT an overwritten written step decides the answer in at least 80 % of cases at every distance from the end.
- P6 Generality. The signs of P1 to P3 hold in each of the three tasks separately.
- P7 Real model. In Ouro 1.4B (a carry loop), the refusal direction added at one loop is retained as its noise rate predicts (ratio within a factor of 2).

A negative result on P1 or P3 means loops can be robust and steerable at once, which would be good news for safety and is reported as such.
Networks with task score below 0.9 on unflagged inputs are excluded from P1 to P4 and listed.

## Not claimed
Nothing here measures consciousness. State persistence is one property that recurrence-based theories discuss, and the study measures only that property.
Small networks cannot show what frontier models do. 
Frozen: 2026-12-25T00:44:55Z
