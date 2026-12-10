# E007: Superstar and Meh weights in the taste profile

**Experiment ID / date:** E007 / 2026-12-09 (M5.5). The tuning block is filled by `apps/eval/deck_eval.py`; the Verdict is written by hand after the run.

## Question

The owner added two ratings: **Meh** (seen, so-so) and **Superstar** (loved it). In the taste profile (`apps/recsys/deck/profile.py`, p2) a Superstar weighs `deck.profile.w_superstar` likes and a Meh film joins the positives at weight `deck.profile.w_meh` (0 = Meh joins nothing but the seen set). The owner priors are `w_superstar: 2.0` and `w_meh: 0.1`. Do other weights beat the priors beyond noise?

## Setup

- Data: MovieLens (`eval.variant`), mapped to the v1.1 catalog. All numbers here are derived from MovieLens (research use only), and the weights are tuned on MovieLens (research licence).
- Labels: MovieLens 5 stars stands in for the app's Superstar (`deck_tune.superstar_threshold: 5.0`; a pre-cutoff rating at or above it is labelled Superstar, which is in the like, seen and label action sets). Meh needs no wiring: 3 to 3.5 stars is already `seen_neutral`. The `evaluate` stage (E000 to E003) does not set the threshold and is unchanged.
- Tuning (`python -m apps.eval.deck_eval tune`, tune half only, ranking mode, discovery source, since the profile only feeds discovery): the grid `deck_tune.ratings.w_superstar` x `w_meh`, on top of the tuned discovery weights (E005), plus the owner prior and "as before" (`w_superstar` 1, `w_meh` 0, the profile before p2) when the grid lacks them.
  - Objective: mean `recall_at_k` with bootstrap CIs (`eval.n_boot`) over users; feasible only if ranking coverage >= `deck_tune.discovery.min_coverage`.
  - Selection: the owner prior from `deck.profile` stays unless another config is feasible and its recall CI low is above the prior's CI high. If several qualify, the best wins (ties within 0.0005 go to the higher `tail_recall_at_k`, then the earlier row).
  - The niche step (E005) runs after this one, with the chosen weights.
- Leakage: tuning sees tune-half users only; everything per user is pre-cutoff.
- Params, grids and the git commit of the run are in `data/eval/deck_tuning.json` (not committed).

## Tuning (tune half)

<!-- TUNING:E007 -->
Discovery source on the tuned discovery weights (w_pop = 0.3, alpha = 0.5, max_k = 8, likes_per_interest = 3), ranking mode; a pre-cutoff MovieLens rating >= 5 is labelled Superstar; Meh = ratings of 3 to 3.5 stars (already seen_neutral). Objective: ranking recall@20. The owner prior (w_superstar = 2, w_meh = 0.1) is kept unless another config is feasible (coverage (ranking) >= 0.05) and its recall@20 CI low is above the prior's CI high; among such configs the best wins (ties within 0.0005 go to the higher tail_recall@20, then the earlier row).

| w_superstar | w_meh |  | recall@20 [95% CI] | hit_rate@20 | tail_recall@20 | coverage (ranking) | feasible | beats prior |  |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.00 | as before | 0.0568 [0.0482, 0.0652] | 0.570 | 0.0116 | 0.053 | yes | no |  |
| 1.00 | 0.10 |  | 0.0613 [0.0521, 0.0698] | 0.609 | 0.0101 | 0.053 | yes | no |  |
| 1.00 | 0.25 |  | 0.0614 [0.0520, 0.0707] | 0.596 | 0.0107 | 0.052 | yes | no |  |
| 1.50 | 0.00 |  | 0.0600 [0.0507, 0.0679] | 0.599 | 0.0089 | 0.053 | yes | no |  |
| 1.50 | 0.10 |  | 0.0602 [0.0512, 0.0683] | 0.599 | 0.0104 | 0.053 | yes | no |  |
| 1.50 | 0.25 |  | 0.0595 [0.0502, 0.0673] | 0.596 | 0.0106 | 0.052 | yes | no |  |
| 2.00 | 0.00 |  | 0.0631 [0.0539, 0.0713] | 0.632 | 0.0111 | 0.053 | yes | no |  |
| 2.00 | 0.10 | owner prior | 0.0650 [0.0557, 0.0735] | 0.639 | 0.0108 | 0.052 | yes | reference | chosen |
| 2.00 | 0.25 |  | 0.0651 [0.0558, 0.0736] | 0.642 | 0.0104 | 0.053 | yes | no |  |
| 3.00 | 0.00 |  | 0.0591 [0.0504, 0.0673] | 0.589 | 0.0115 | 0.054 | yes | no |  |
| 3.00 | 0.10 |  | 0.0577 [0.0487, 0.0657] | 0.583 | 0.0119 | 0.053 | yes | no |  |
| 3.00 | 0.25 |  | 0.0616 [0.0528, 0.0701] | 0.613 | 0.0110 | 0.053 | yes | no |  |

Chosen: w_superstar = 2, w_meh = 0.1 (owner prior kept; 12 configs tried).

Tune half only: n = 302 users of 605 sampled, ml-latest-small, 10 session rounds, seed 42. derived from MovieLens (research use only); weights tuned on MovieLens (research licence). popularity = today's TMDB popularity, which favours films still famous now.
<!-- /TUNING:E007 -->

## Verdict

Keep the owner priors, `w_superstar: 2.0` and `w_meh: 0.1`. No other config of the 12 has a recall@20 CI low above the prior's CI high (0.0735); every challenger's CI overlaps the prior's, so the grid shows no clear win. The prior is also the best or tied for best on point estimates: recall@20 0.0650 against 0.0568 for "as before" (`w_superstar` 1, `w_meh` 0) and 0.0651 for `w_superstar` 2 with `w_meh` 0.25, a difference far inside the noise. Superstar weights of 1.5 and 3 are lower than 2, and the surface is flat (recall@20 0.057 to 0.065), so the tune half cannot rank the weights finely. Coverage stays at 0.052 to 0.054 for every config (floor 0.05).

Caveats: MovieLens 5 stars stands in for the app's Superstar, and Meh is the 3 to 3.5 star band; real Superstar and Meh taps may behave differently, so these weights stay a prior to retest with personal data. Adding Superstar labels changed the simulated feedback itself, so the E004 to E006 numbers moved slightly when they were regenerated (see those records); the discovery and history weights tuned on the new labels are unchanged from `params.yaml`.
