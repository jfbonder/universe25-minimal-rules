# Analysis plan: a minimal set of local rules for the macroscopic dynamics of Universe 25

**Date:** 2026-12-01. **Status:** to be deposited with a third-party timestamp (Zenodo/OSF DOI) **before** any production run. Production runs are blocked by the run script until a DOI is supplied.
**Frozen evaluator:** `u25/objectives_A.py`, SHA-256 `0bb097c205f20ceef6fe64f006f32bf283adfb94843a8eb9c02314ebdc1e639a`.
**Frozen model code:** directory `u25/` as in commit `f00c6b98156371ee0afd1ebe1e1510983c689303` (git tree `270cf05a98b54d120ae9fcf52f93347efdf514ea`, checked by the run script). Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2.

## 1. Question

Which is the **minimal set of local, individual-level rules** that, with realistic demography for *Mus musculus*, reproduces **qualitatively** the macroscopic course of Calhoun's Universe 25 (Calhoun 1973): growth, stagnation well below the spatial capacity, an abrupt end of births, and extinction? Minimality means **sufficiency** (the set reproduces the essential patterns, H1) and **necessity** (removing any one rule makes at least one essential pattern fail, H2). One pattern is held out of calibration and tested once (H3). Individual behaviour, internal-state classes and the quantitative match to Calhoun's numbers are outside the scope.

## 2. Model

**Space and time.** A 30 × 30 lattice with hard boundaries (L = 30); one step = one week. Each animal has sex, age (weeks), cell, a reproductive state s ∈ [0, 1] and pairwise affinities F_ij ≥ 0. Order within a week: movement; occupancy; affinity update; state update; reproduction; ageing; mortality.

**The four rules.**

1. **Crowding damage.** s ← clip(s + r − γ (m − m_c)₊, 0, 1), where m is the number of animals in the cell, excluding nestlings. γ = 0.15, m_c = 16.
2. **State-proportional conception.** A reproductive female that is not pregnant mates with a random reproductive male in her cell and conceives with probability p0 · s_f · s_m. Pup survival does not depend on s (q = 0.80, constant).
3. **Long life.** Weekly age-dependent death probability 1/(1 + exp(−k (a − a_max))), with a_max = 120 weeks and k = 0.15. Reproduction runs from 6 to 80 weeks.
4. **Attraction α.** Each animal moves to one of the 9 cells of its Moore neighbourhood, staying put included, with weight 1 + α Σ_{j in cell} F_ij. Affinities with animals at Chebyshev distance ≤ 1 are reinforced, F ← (1 − η) F + η with η = 0.20. All other affinities decay, F ← (1 − δ) F with δ = 0.01, and are pruned below 10⁻⁶. α = 12.

**Condition r ≪ γ.** Adult recovery is much slower than crowding damage: r = 0.001, so r/γ = 0.007 ≲ 0.02. This is a parameter regime of rule 1, not a separate rule. It is examined as an exploratory sweep (§6).

**Demography.** This is the working condition, not a rule.

| Quantity | Value | Source |
|---|---|---|
| Background mortality μ_bg | 0.003 /week, independent of age and s | No published rate for enclosures (Calhoun 1973 gives none). It sits below the laboratory upper bound of ≈ 0.0056/week implied by the median lifespan of C57BL/6J, ≈ 124 weeks (Yuan et al. 2009, *Aging Cell* 8:277). |
| Gestation | 3 weeks (no new conception while pregnant) | 19–21 d (MGI/JAX laboratory references) |
| Nest period | 3 weeks: pups immobile in the birth cell and not counted in m | Weaning at 21 d (laboratory); ≈ 27 d implied in Calhoun (1973, p. 82) |
| Litter size at birth | 3–10, probabilities 0.03, 0.07, 0.15, 0.25, 0.23, 0.15, 0.08, 0.04 (mean 6.55) | 6–8 at birth (JAX) |
| Pup survival q | 0.80 | Pre-weaning loss of 15–26 % (Morello et al. 2020, *PLoS ONE* 15:e0236290) |
| Reproductive ages | 6–80 weeks | Maturity at 5–8 weeks (laboratory); end of reproduction at ≈ 560 d (Calhoun 1973, p. 82) |
| Senescence | a_max = 120 weeks, k = 0.15 | Median of ≈ 124 weeks in the laboratory (Yuan et al. 2009); "large numbers lived to 800 days" (Calhoun 1973, p. 82) |
| Initial condition | 200 males and 200 females, ages uniform on the integers 4–52 weeks, s = 1, uniform random cells | — |

**p0 is fixed by the growth time, not calibrated.** p0 = 0.105. With the damage switched off (γ = 0), the model doubles in 53 d [52.8; 53.4] (OLS slope of ln N between 2 N0 and 8 N0, n = 100, bootstrap CI). This is of the order of the ≈ 55 d doubling of Calhoun's growth phase (1973, p. 83). The doubling time is reported only as an order-of-magnitude comparison and is not a pattern.

**Calibration.** α, γ, m_c and r were calibrated against the essential patterns only (§3), with base seeds 12001–12300, which are disjoint from the production seeds. The reserved pattern was never computed. Above α ≈ 0.5, the macroscopic dynamics is insensitive to α; α = 12 lies on the plateau α ≥ 6.

**Exploratory runs made before deposit (disclosed).** Besides calibration, the following ensembles were run and inspected before this plan was deposited; none uses production seeds and none computed the reserved pattern.
- Maternal inheritance of s (base seed 13100, n = 200 per arm): pups born with s = 1 (inherit_weight 0) or 0.5 give the same pass rates as the reference (all Newcombe intervals include 0; O5 0.76 vs 0.78). Inheritance is kept in the reference and reported as not necessary.
- Small robustness ensembles (base seed 13700, n = 40 per arm): μ_bg ∈ {0, 0.008}, gestation and synchronous ages, L ∈ {15, 60}. With μ_bg = 0.008 the joint criterion fell to 0.63, and with L = 15 to 0.68 (renewed breeding). These arms are repeated in production (§7, E1 and E5) with n = 200 and 60.
- Snapshot runs for the model figure (base seed 13800, n = 12) and runs for the extinction-time bound of the Supplementary Material (seeds outside 25100–25700).

**All parameters of preset `A_core` (`u25/params.py`).** grid_size 30, periodic False; n_males 200, n_females 200, initial_age_dist "uniform", initial_age 4, initial_age_hi 52, initial_s 1.0; eta 0.20, delta 0.01, eps 1e-6, alpha 12.0; m_c 16, gamma 0.15, rec (= r) 0.001; p0 0.105, conc_s_exp (a) 1.0, neonatal_s_exp (b) 0.0, neonatal_survival 0.80; repro_age_min 6, repro_age_max 80; litter as above, p_male 0.5; inherit_weight 1.0, s_newborn_base 1.0 (pups take their mother's state); a_max 120, k_mort 0.15, mu_bg 0.003; gestation_weeks 3, nest_period 3, refractory_weeks 0; move_substeps 1, async_move False, mate_radius 0, mating_rule "random"; T 2000; max_pop 15000 (raised to 40000 in production, §7).
Every other rule is at its neutral value: no social mortality (social_hazard = social_mortality_factor = 0), no refuges, no crowd aversion, no age window of plasticity, no social learning of recovery, no jumps, and no territorial defeat.

## 3. Patterns and criteria

These are copied from the frozen evaluator. Each run gets PASS, MARG or FAIL; anti-patterns get TRIGGERED or CLEAR. NA and ERR never count as a pass.

**Definitions.**
- **t_pk** is the week of the maximum of N smoothed with a centred 5-week moving average (truncated at the edges). **N_pk** = max N (raw).
- **K_γ** = m_c L².
- **B4(t)** is the number of births over the 4 weeks ending at t. t_Bmax = argmax B4.
- **t_B99** is the first week in which cumulative births reach 99 % of the run total.
- **T_ext** is the first week with N = 0.

**Truncated runs.** A run that exceeds max_pop is stopped. It scores FAIL in O5, O6, O7, O8, O9 and A2, and O4 is FAIL as well. A1, A3 and A4 are evaluated on the recorded series.

| Role | Code | PASS (MARG) |
|---|---|---|
| Essential (declared generic) | O4 | ρ = N_pk/K_γ ≤ 0.8 and f0 = 1 − (fraction of occupied cells at t_pk) ≥ 0.10. MARG: ρ ≤ 0.8 with 0.05 ≤ f0 < 0.10, or 0.8 < ρ ≤ 1 with f0 ≥ 0.10. |
| Essential | O5 | Abrupt end of births: ν5 = N(t_B99)/N_pk ≥ 0.7, Δ5 = (t_B99 − t_pk)/t_pk ≤ 0.5, and t_Bmax ≤ t_pk. MARG: ν5 ≥ 0.5 and Δ5 ≤ 1. |
| Essential | O6 | No post-peak rebound of the smoothed N of amplitude ≥ 0.1 N_pk, and birth hysteresis A_H ≤ 0.10. MARG: no rebound and A_H ≤ 0.25. A_H is defined below the table. |
| Essential | O7 | N = 0 before T. At the ensemble level, P_ext ≥ 0.9 is also required. |
| Essential anti-pattern | A1 | Triggered by a plateau: ≥ 80 % of the post-peak weeks have the smoothed N within ±10 % of N_pk, together with T_ext − t_pk ≥ 100 weeks and ρ ≥ 0.8. |
| Essential anti-pattern | A2 | Triggered by renewed natality (after B4 first falls below 1 % of its maximum, B4 later returns to ≥ 10 % of it) or by ≥ 2 rebounds of N. |
| Essential anti-pattern | A3 | Triggered if per-capita fecundity falls to half of its growth-phase level only after t_pk + 2. A3 is defined below the table. |
| Essential anti-pattern | A4 | Triggered if social deaths make up ≥ 50 % of post-peak deaths. It is structurally CLEAR here, because the model has no social mortality. |
| Desirable | O8 | (T_ext − t_pk)/t_pk ≥ 1 (MARG ≥ 0.5). NA if the run does not go extinct. |
| Desirable | O9 | In the first post-peak week with 0 < N ≤ 0.05 N_pk: minimum age ≥ 0.8 (t − t_B99) and female fraction > 0.5. MARG: only the first condition holds. |
| **Reserved** | **O8b** | Slow initial decline: ν8b = N(t_pk + round(0.31 t_pk))/N_pk ≥ 0.8 (MARG ≥ 0.6). Calhoun: 0.93. If the run went extinct before that week, ν8b = 0. NA if the run is censored before it. |

**Details of O6 and A3.**
- A_H is computed at the levels 0.2, 0.35 and 0.5 of N_pk. At each level, the per-capita birth rate B4/(4N) is taken near that level on the decline (within ±0.05 N_pk, averaged) and divided by its value at the first crossing on the rise. A_H is the mean of the three ratios.
- A3 uses the growth window [t1, t2]: t1 = max(1, first week with N ≥ 2 N0), and t2 = first week after t1 with N ≥ 0.3 N_pk. b_B is the median per-capita fecundity (B4/4 per reproductive female) in that window. The halving time is the first week after t1 that starts 4 consecutive weeks below 0.5 b_B. If there is no halving time, A3 is triggered when the run went extinct.

**Run status.** A run is **pass** if all of O4–O7 are PASS and all of A1–A4 are CLEAR. It is **marginal** if there is no FAIL, NA or ERR, no anti-pattern is triggered and at least one criterion is MARG. Every other run is **fail**.

**Ensemble rate.** The rate of a criterion is the number of PASS (CLEAR for A1–A4) over n, with NA and ERR counted in the denominator.

**Joint criterion.** All eight essentials (O4–O7, A1–A4) have a 95 % Wilson lower bound ≥ 0.8, and P_ext ≥ 0.9.

**Out of scope, not evaluated:** the founding phase, the patterns about internal states and behaviour, and patterns that depend on social classes.

## 4. Frozen evaluator

The evaluator is `u25/objectives_A.py`, with SHA-256 `0bb097c205f20ceef6fe64f006f32bf283adfb94843a8eb9c02314ebdc1e639a`. The hash was recomputed on 2026-12-01 and matches the value registered when the evaluator was frozen.
- The evaluator is self-contained: it depends only on NumPy, pandas, SciPy and the parameter class.
- O8b is implemented only in `evaluate_reserved_A`. No other function calls it, and it appears in no output.
- The run script and the confirmatory script refuse to run if the hash differs. Any change to the evaluator goes to the deviation table.

## 5. Confirmatory hypotheses

All three hypotheses are tested on the confirmatory ensembles of §7 (base seed 25100, n = 200 per arm, common random numbers across arms).

**H1 (sufficiency).** The 4-rule model reproduces the essential patterns: in the reference ensemble, each of O4, O5, O6, O7, A1, A2, A3 and A4 has a 95 % Wilson lower bound ≥ 0.8, and P_ext ≥ 0.9. This is the evaluator's joint criterion. *Disclosed in advance:* in calibration at these parameter values, O5 was 0.80 with a Wilson lower bound of 0.75 (n = 300 pooled). H1 is therefore expected to be decided by O5 and may fail. The criterion will not be changed. The failing runs (late litters in small, isolated groups that are never damaged) will be described as they are.

**H2 (necessity).** Removing any one of the four rules makes at least one essential pattern fail. The removal arms are:

| Rule removed | Arm (overrides on the reference) | Essentials eligible for the claim |
|---|---|---|
| Crowding damage | γ = 0 | Any of O4–O7, A1–A4 |
| State-proportional conception | a = 0 (conception probability p0, independent of s; with b = 0, reproduction no longer depends on s) | Any |
| Long life | a_max = 60 weeks, reproduction up to 50 weeks | Any |
| Attraction α | α = 0 | **O4 only**, run without an effective population cap (max_pop = 40 000 ≈ 2.8 K_γ; the number of capped runs is reported) |

- An arm **loses** an essential if its 95 % Wilson upper bound is < 0.8 **and** the 95 % Newcombe (hybrid score) interval for (reference − arm) excludes 0.
- H2 holds if all four arms lose at least one eligible essential.
- The patterns that the α = 0 arm does reproduce are reported as well. The claim about attraction is that without aggregation the colony collapses at, not below, the spatial capacity.
- The Newcombe interval assumes independent arms. Under common random numbers the arms are positively correlated, so the interval is conservative.

**H3 (reserved pattern).** In the reference ensemble, the O8b PASS rate has a 95 % Wilson lower bound ≥ 0.8.
- O8b is computed **once**, with `evaluate_reserved_A`, after all production ensembles are complete and after H1 and H2 have been evaluated and recorded.
- In the same single pass, O8b is computed descriptively for every production ensemble except the Morris design.
- The script refuses a second computation.
- The distribution of ν8b is reported with Calhoun's 0.93 marked, whatever the result.

## 6. Exploratory analyses

None of these analyses supports a confirmatory claim. For each ensemble, the following are reported:
- the rates and Wilson CIs of O4–O9 and A1–A4;
- the joint criterion and P_ext;
- the medians of N_pk/K_γ, f0, t_pk and T_ext.

**Nulls and genericity.** The four nulls are γ = 0, α = 0, short life (the confirmatory arms) and pure random movement. Pure random movement is α = 0 plus relocation each week to a uniformly random cell.
- A criterion is **generic** if it passes (rate ≥ 0.8) in at least two nulls.
- A null **discriminates** on a criterion if its Wilson upper bound is < 0.8 and the Newcombe interval of (reference − null) excludes 0.
- These results are shown as a patterns × nulls heat map.

**Robustness and scale.**
- Background mortality μ_bg ∈ {0, 0.001, 0.003, 0.008}/week.
- Gestation ∈ {2, 3, 4} weeks.
- Initial ages: synchronous (all 4 weeks) or dispersed (U[4, 52], the reference).
- move_substeps ∈ {1, 2, 4, 7}. 7 equals one movement step per day. The following are reported:
  - D_eff = ⟨|Δr|²⟩/4 per week, for non-nestlings in weeks 1–20, over 10 re-simulated replicates;
  - t_mix = L²/(4 D_eff);
  - t_det = t_½ − t_on, where t_on is the first week with ≥ 5 % of animals in cells with m > m_c and t_½ is the first week with mean adult s < 0.5 (medians);
  - the ratio t_mix/t_det.
- α ∈ {0, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24}, to locate the aggregation threshold and the plateau.
- r ∈ {0, 0.001, 0.003, 0.01, 0.02, 0.05, 0.15}, to show the condition r ≪ γ.
- L ∈ {15, 30, 60} at fixed density: N0 and max_pop scale with L².
- Founders: 8 animals (4 + 4) aged 7 weeks in the central cell.

**Global sensitivity (Morris elementary effects).**
- **Factors and ranges:**
  - α, log-uniform on [0.5, 24];
  - γ ∈ [0.05, 0.40];
  - m_c ∈ {10, …, 20};
  - r ∈ [0, 0.01];
  - p0 ∈ [0.085, 0.125];
  - μ_bg ∈ [0, 0.008];
  - gestation ∈ {2, 3, 4} weeks;
  - a_max ∈ [100, 140].
- **Design:** 4 levels, Δ = 2/3, 20 random trajectories (180 points, design seed 25799), 10 replicates per point with common random numbers.
- **Outputs:** the per-point fraction of runs with status pass, the O5 rate, P_ext and N_pk/K_γ, summarised by μ* and σ.
- **Calhoun-like fraction:** the fraction of design points with a pass fraction ≥ 0.8. It is reported without post-hoc restriction.

**Doubling time.** It is reported as in §2, as an order-of-magnitude comparison.

## 7. Ensembles

Every run uses T = 2000 weeks and starts from preset `A_core` with the overrides listed. The seed of replicate i is `numpy.random.default_rng(SeedSequence([base_seed, i]))`, i = 0..n−1.
- max_pop = 40 000 at L = 30 (scaled with L²) in every production run. The reference never approaches 15 000 (N_pk ≈ 1600), so for it the cap only changes when a run would be stopped.
- The seeds are disjoint from all calibration seeds.
- The machine-readable ensemble specifications (`specs/prod_A/*.json`, including the Morris design) are deposited with this plan. All seeds are written to a top-level `meta.json` of the production output and to each ensemble's `meta.json`.

| Stage | Arms | n per arm | Base seed |
|---|---|---|---|
| Confirmatory: reference, removals and nulls | reference; γ = 0; a = 0; short life; α = 0; random movement | 200 | 25100 |
| Demography | reference; μ_bg 0, 0.001, 0.008; gestation 2, 4; synchronous ages | 200 | 25200 |
| Mobility | move_substeps 1, 2, 4, 7 | 200 | 25300 |
| α sweep / r sweep | 11 values of α / 6 values of r (r = 0.001 is α = 12) | 100 | 25400 |
| Size | L = 15, 30, 60 | 60 | 25500 |
| Founders | 8 animals | 100 | 25600 |
| Morris | 180 points | 10 | 25700 |

In total there are 7180 runs. The sample sizes are fixed in advance: there is no optional stopping and no run is excluded. A run that ends in a software error is re-run once with the same seed. If the error persists, it counts as ERR, which is a failure, and is listed in the deviation table.

## 8. Statistics

- Proportions get 95 % Wilson score intervals. Differences between arms get 95 % Newcombe hybrid-score intervals.
- A Wilson lower bound ≥ 0.8 is equivalent to rejecting H0: π ≤ 0.8 with the one-sided score test at level 0.025.
- **Multiplicity:** there is **no adjustment** across H1–H3. The justification has three parts:
  - each hypothesis is an intersection–union test: it holds only if every component holds, so its size is at most the component level, 0.025;
  - the central claim, minimality, is the conjunction H1 ∧ H2, again an intersection–union test;
  - H3 is a single, separately reported validation.
- As a sensitivity analysis, Holm-adjusted decisions are reported at a family level of 0.025 (one-sided). Each hypothesis's p-value is the largest of the score-test p-values of the components it requires; for H2, the component of an arm is its smallest p-value among its eligible essentials. Any hypothesis whose decision changes under Holm is flagged.
- Descriptive summaries are medians with interquartile ranges.
- Deposited with this plan: the single production script (`run_A.sh`) and the confirmatory analysis script (`prod_A_confirm.py`). The production script checks the evaluator hash, the frozen code tree and the deposit DOI before running.

## 9. Deviations

Any change after deposit goes into a deviation table in the Supplementary Material and is never silently applied. This covers criteria, thresholds, parameters, arms, n, seeds, the evaluator (new hash), the code (new commit), the analysis code, and runs that are lost or re-run.

| # | Date | Section | Planned | Done instead | Reason | Effect on conclusions |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |

**Reference.** Calhoun, J. B. (1973). Death squared: the explosive growth and demise of a mouse population. *Proc. R. Soc. Med.* 66: 80–88.
