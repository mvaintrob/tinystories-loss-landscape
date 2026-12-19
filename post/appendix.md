# Appendix to "The local loss landscape of TinyStories"

This appendix holds the precise versions of what the post states heuristically, the comparison with a single Gaussian on all the weights, how the fits were done and repeated, how much the results depend on the sample of contexts, and what is not established.

Conventions. The landscape is $p$, an approximation is $q$, the prior is $\pi$. All numbers are for the last MLP block of the LayerNorm-free model and are totals in nats over all 33,024 weights unless a unit is given. The score of an approximation is the two KL divergences summed, $J = D_{KL}(q,p) + D_{KL}(p,q)$. "Main neighborhood" is a prior standard deviation of 0.010 per weight, "wide" is 0.032.

## Precise statements

### What is measured

The landscape is the distribution $p(\theta) \propto \pi(\theta)\, e^{-\beta L(\theta)}$, where $L$ is the loss averaged over $n$ contexts and $\pi$ is a Gaussian centered on the trained weights with the same standard deviation for every weight. The reduced free energy is

$$
\bar{F}=-\log \int \pi(\theta)\,e^{-\beta\,(L(\theta)-L^{*})}\,d\theta\;=\;D_{KL}(p,\pi)+\beta\,(E_p[L]-L^{*}),
$$

with $L^*$ the loss of the trained weights. For any other distribution $q$, the same expression with $q$ in place of $p$ is larger by exactly $D_{KL}(q, p)$. "The Ansatz leaves x% of the reduced free energy unexplained" means $D_{KL}(q,p)/\bar F = x\%$. The other direction, $D_{KL}(p,q)$, is measured with Monte Carlo samples of the landscape.

### Level sets versus the smoothed version (true loss)

- A typical sample of the smoothed distribution is not within $\epsilon = 1/\beta$ of the trained model's loss. It is worse by 0.23 nats per token at $\beta$ = 3,000 (where $\epsilon$ = 0.0003) and by 0.03 at $\beta$ = 30,000: hundreds of $\epsilon$, because many directions each cost a fraction of $\epsilon$.
- Correspondingly, the volume term $D_{KL}(p,\pi)$ is only part of $\bar F$: 27%, 42% and 75% of it at $\beta$ = 3,000, 10,000 and 30,000. The rest is the average excess loss.
- The trained weights are close to, but not exactly at, the lowest loss in the basin.

### How good the fit is (true loss)

- **Main neighborhood, 65,498 contexts:** the Ansatz leaves 3.0, 11.2 and 29.6 nats of 945, 2,086 and 3,390 at $\beta$ = 3,000, 10,000 and 30,000. That is 0.3%, 0.5% and 0.9% unexplained.
- **Wide neighborhood, 1,024 contexts, $\beta$ = 300:** 53 nats of 862, or 6%.
- **The other direction:** $D_{KL}(p,q)$ is within a factor of 1.5 of the numbers above in every row.
- **Strictly closed form** (one matrix inversion per sample of $W$, no iteration): about three times the error, 1.3% against 0.4% in the experiment where both were scored.

The scores of the MSE model are in the post's table.

### Population loss against sample loss (true loss)

All at $\beta$ = 3,000 in the main neighborhood; distances are KL divergences per direction.

1. **The population landscape is approximated directly.** Take the loss averaged over a pool of two million contexts as the population loss. Its landscape can be sampled by a sampler that sees a fresh minibatch at every step, and the Ansatz can be fitted to it on fresh data. The two are about 9 nats apart, around 1% of the reduced free energy, and their slices agree to within 0.04 nats on all twelve planes drawn.
2. **A landscape built from a finite sample is a noisy copy of the population one.** Its distance to the population landscape falls as $1/n$: 35 nats at 65,000 contexts (measured), and by the same scaling about 140 at 16,000 and 580 at 4,000. Slices stop moving visibly at about 260,000 contexts. So below a few hundred thousand contexts, resampling the data moves the landscape by more than the Ansatz misses it.
3. **The quality of the fit does not depend on the sample size.** Fitted and scored on the same $n$ contexts, the Ansatz leaves 0.3-1.2% unexplained for every $n$ from 4,000 to 65,000.

![The population landscape against the Ansatz fitted on fresh data](figs/pool_ansatz.png)

*The population landscape (sampled with fresh data at every step) against the Ansatz fitted on fresh data, on twelve planes.*

Limits: one temperature only (larger $\beta$ needs more data, and the population check has not been repeated there); the population reduced free energy is an estimate of 950-1,000 nats from the trend in $n$, not a measurement; and about 11 of the 18 nats summed over both directions come from solving the Ansatz's second step on 262,144 contexts instead of on fresh data. The same questions for the MSE model are in "How much the result depends on the sample of contexts" below.

### The takeaways of the introduction, one by one

The first four are measured on the MSE model in three experiments, given in the order (0.010, 30,000) / (0.032, 3,000) / (0.032, 30,000) as (neighborhood size, $\beta$), with 256 posterior samples against 256 draws of each approximation on 16,384 contexts.

**1. Draws from the approximation are functional networks.**

| Neighborhood, $\beta$ | True loss, posterior samples (nats per token) | True loss, Ansatz draws (nats per token) | True loss, Gaussian-process-like Ansatz draws (nats per token) | MSE loss, posterior / Ansatz (nats per token) |
| --- | --- | --- | --- | --- |
| 0.010, 30,000 | 2.1941 | 2.1948 | 2.2261 | 0.1274 / 0.1275 |
| 0.032, 3,000 | 3.3080 | 3.3140 | 3.7581 | 1.2014 / 1.2090 |
| 0.032, 30,000 | 2.3769 | 2.3805 | 2.5488 | 0.3131 / 0.3160 |

*Means over 256 networks and 16,384 contexts, in nats per token. The trained model's true loss on these contexts is 2.0796. The standard error of a mean true loss is 0.0003, 0.002 and 0.0005.*

Context by context, the change of the true loss relative to the trained model correlates 0.833 / 0.968 / 0.973 between Ansatz draws and posterior samples; two halves of the posterior samples correlate 0.825 / 0.968 / 0.970 with each other, so the Ansatz is at the ceiling.

**2. The most constrained neurons are the ones whose removal hurts most.** A neuron's information is the KL divergence from the prior of the marginal of all its weights (incoming and readout) under the Ansatz. Rank correlations over the 256 neurons:

| Per-neuron information against | 0.010, 30,000 | 0.032, 3,000 | 0.032, 30,000 |
| --- | --- | --- | --- |
| rise of the MSE loss when the neuron is knocked out of the trained model | 0.91 | 0.85 | 0.89 |
| rise of the true loss when it is knocked out | 0.74 | 0.68 | 0.71 |
| the same as the first row, incoming weights' information alone | 0.59 | 0.66 | 0.63 |
| the same, readout weights' information alone | 0.84 | 0.84 | 0.85 |

*Spearman rank correlations over 256 neurons. The 0.91 and 0.74 quoted in the post are the first column; they are for all of a neuron's weights, and most of the signal is in the readout.*

The information is spread evenly: the median neuron holds 3.1 / 7.0 / 28.9 nats, the largest 8.6 / 11.7 / 56.0, and the top 10% of neurons hold 15% / 13% / 13% of the total.

**3. Neurons are close to independent pair by pair, and the weak couplings add up.** Under the fitted Gaussian on $W$, the mutual information between two neurons' incoming weights is 0.002 / 0.0006 / 0.003 nats for the median pair and 0.17 / 0.058 / 0.52 for the most coupled pair, against several nats of information per neuron. Summed over the 32,640 pairs it is 149 / 48 / 211 nats. Cutting the Gaussian on $W$ down to one 65 × 65 block per neuron (keeping the exact readout) shows what the couplings are worth:

| Neighborhood (s.d. per weight) | $\beta$ | Ansatz, $J$ (nats) | Per-neuron-block Ansatz, $J$ (nats) | Gaussian-process-like Ansatz, $J$ (nats) |
| --- | --- | --- | --- | --- |
| 0.010 | 30,000 | 16.7 ± 1.5 | 462 ± 9 | 1,828 |
| 0.032 | 3,000 | 74.9 ± 2.9 | 195 ± 5 | 3,134 |
| 0.032 | 30,000 | 345 ± 7 | 902 ± 12 | 13,193 |

*MSE model, second run's chains and fit, totals over all 33,024 weights; ± is the standard error from 16 + 16 points. The blocks are cut from the dense fit, not refitted.*

The extra score of the block version (445, 120 and 557 nats) equals the KL divergence between the dense Gaussian and its block version on $W$ alone, so the loss is entirely the dropped correlations.

**4. Pairs are coupled when they write in the same direction.** Over the 32,640 pairs, the mutual information has rank correlation 0.85 / 0.84 / 0.74 with the overlap of the two neurons' readout vectors, and 0.03 / 0.02 / 0.10 with the correlation of their activations. The cross-neuron block of the Gauss–Newton curvature at the trained weights predicts it with rank correlation 0.89 / 0.89 / 0.79. The most coupled pairs are the same in all three experiments.

**5. No singular structure at the scales tested.** In the main neighborhood no strongly non-Gaussian slice has been found along the directions examined: the 256 single-neuron rescaling planes of the MSE model are within 0.01 nats of Gaussian (one at 0.11), and the Ansatz matches every slice drawn, for both losses. In the wide neighborhood, a search along the lowest-curvature directions at typical models finds crescents, rings and two-lobed slices in a few directions involving one or two neurons each (see "Soft-direction planes" below). How much probability they carry is not known, and that search has not been run in the main neighborhood. At ten times the main size, single neurons switch between an "on" and an "off" state and no single Gaussian on $W$ describes the landscape; the post's scores stop at 0.032.

**6. A single Gaussian on all the weights is far worse.** For the MSE model, the best Gaussian in the $D_{KL}(q,p)$ direction is at 279 nats in the main neighborhood at $\beta$ = 30,000, against 9 for the Ansatz; details in the next section. For the true loss, the single Gaussian of the tables scores 97 and 929 nats at $\beta$ = 3,000 and 30,000 against 7 and about 60 for the Ansatz.

**The Gaussian-process-like Ansatz** (the prior on $W$, fitted distribution of $A$ given $W$) leaves 7%, 14% and 34% of the true loss's reduced free energy at $\beta$ = 3,000, 10,000 and 30,000.

## The single Gaussian

Four different Gaussians appear in the post and here:

- **The single Gaussian of the tables.** Built from the Ansatz: the same Gaussian on $W$, a readout center that is linear in $W$, and a fixed readout covariance. It is not optimized.
- **The optimized full Gaussian.** A Gaussian on all 33,024 weights with a free mean and a free dense covariance, chosen to minimize $D_{KL}(q,p)$. No Gaussian is closer to the landscape in that direction.
- **The best Gaussian for a slice.** On one 2-dimensional plane, the Gaussian with the slice's own mean and covariance. No Gaussian on all the weights can beat it on that plane.
- **The Laplace expansion,** the second-order expansion of the landscape at the trained weights.

### The optimized full Gaussian (MSE model)

| Neighborhood (s.d. per weight) | $\beta$ | Single Gaussian of the tables, $J$ (nats) | Optimized full Gaussian, $J$ (nats) | Optimized, $D_{KL}(q,p)$ (nats) | Optimized, $D_{KL}(p,q)$ (nats) | Ansatz, $J$ (nats) | Ansatz, $D_{KL}(q,p)$ (nats) | $D_{KL}(p,\pi)$ (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.010 | 30,000 | 747 ± 1 | 596 ± 1 | 279 | 317 | 16.7 ± 1.5 | 9 | 2,447 |
| 0.032 | 3,000 | 4,760 ± 6 | 2,372 ± 2 | 988 | 1,383 | 74.9 ± 2.9 | 37 | 3,027 |
| 0.032 | 30,000 | 20,601 ± 33 | 10,038 ± 25 | 2,785 | 7,253 | 345 ± 7 | 168 | 11,669 |

*MSE model, 65,498 contexts, totals over all 33,024 weights. Both Gaussian columns are measured with 1,024 draws of the Gaussian and all kept samples of the chains (1,920 from 16 chains; 960 from 8 chains in the middle row); ± is the standard error. The split of J into its two directions uses the free energy estimated with the Ansatz. The Ansatz columns are the second run's, from 16 + 16 points.*

- **Main neighborhood.** Optimizing removes a fifth of the single Gaussian's score. The optimized Gaussian is 36 times further from the landscape than the Ansatz, and its $D_{KL}(q,p)$ of 279 nats is 11% of $D_{KL}(p,\pi)$.
- **Wide neighborhood.** Optimizing helps much more here: the score falls by half, and $D_{KL}(q,p)$ by 67% and 77% (from 2,999 and 11,889). The optimized Gaussian is still 32 and 29 times further from the landscape than the Ansatz, and its $D_{KL}(q,p)$ is 33% and 24% of $D_{KL}(p,\pi)$. Most of what remains is in the other direction, $D_{KL}(p,q)$, which the fit does not optimize.
- **Against the Gaussian-process-like Ansatz.** The single Gaussian of the tables is worse than the Gaussian-process-like Ansatz in the wide neighborhood. The optimized one is better than it in all three experiments (596, 2,372 and 10,038 against 1,828, 3,134 and 13,193).
- **What is optimized.** $D_{KL}(q,p)$ only. A Gaussian chosen to minimize $J$ or $D_{KL}(p,q)$ would score differently; with 16,640 × 16,384 free cross-covariances and a few thousand posterior samples, the forward direction cannot be fitted from samples.

How it is fitted. The minimizer of $D_{KL}(q,p)$ over Gaussians is the one whose mean has zero expected gradient of the energy and whose precision matrix equals the expected Hessian of the energy, both under the Gaussian itself. The fit iterates those two conditions from the single Gaussian of the tables, with the expectations taken over draws of $W$ and the readout integrated in closed form. It uses no posterior samples. The closed forms agree with automatic differentiation to rounding error, and the starting point reproduces the single-Gaussian row of the post's table (747 ± 1 here against 752 ± 13). In the main neighborhood the fit converges in 10 steps and a continuation with twice the samples moves the score by 5 nats. In the wide neighborhood the fit flattens after 20 steps at $\beta$ = 3,000 and after 40 at $\beta$ = 30,000, where the first steps had to be shortened to keep the precision matrix positive definite. Each step's precision matrix carries sampling noise, so the table gives the precision averaged over the late steps; that is about 30 nats better in $D_{KL}(q,p)$ than the last single step at both temperatures (988 against 1,016, and 2,785 against 2,814). At $\beta$ = 30,000 two successive continuations give 2,799 and 2,785.

The optimized full Gaussian has not been fitted for the true loss. There the only step in that direction is a re-centering (next subsection).

### True loss: planes where the single Gaussian is furthest off

Main neighborhood, 16,384 contexts, $\beta$ = 3,000.

![One plane through a typical low-loss model: true landscape and Ansatz coincide, the single Gaussian is centred 6.4 standard deviations away; control plane on the right](figs/hero_main.png)

- **How the plane was chosen.** It passes through one typical low-loss model. Its horizontal axis is the direction, among the readout weights, in which the single Gaussian's prediction for this model's incoming weights is furthest from the Ansatz's. That direction is different for every model, so it was chosen separately for each one.
- **What it shows.** On that plane the single Gaussian is centered 6 standard deviations from the true landscape (5.7 to 6.4 over eight independent models), while the Ansatz matches it to within 0.01 nats.
- **The control.** On a plane of two random readout directions (right panel) all three coincide. The Gaussian's error cannot be seen along any direction fixed in advance.
- **What it does not test.** The incoming weights $W$ are held fixed, so this plane checks only the Ansatz's second step (the readout given $W$), not its Gaussian on $W$.
- **Which Gaussian.** The single Gaussian of the tables, not an optimized one. The picture is selected for the Gaussian's failure, not for singular structure.

The same at $\beta$ = 30,000 on 65,498 contexts:

![One plane through a typical low-loss model at beta = 30,000: true landscape and Ansatz coincide, the single Gaussian is centred 19 standard deviations away; control plane on the right](figs/hero_b30000_hero_main.png)

- **What it shows.** The single Gaussian is now centered 19 standard deviations from the true landscape (18.7 to 19.4 over four independent models), three times further than at $\beta$ = 3,000. The Ansatz matches the true landscape to within 0.003 nats.
- **Control.** On a plane of two random readout directions the single Gaussian is off by 0.01 to 0.06 nats and the Ansatz by 0.0002.
- **Is that Gaussian unfairly centered? No.** It is expanded at the center of the Gaussian on $W$, where no typical model sits, so part of its offset could have been an artefact. Re-centering it on the average offset over 8 draws of $W$ moves it from 18.7-19.4 standard deviations off to 14.4-14.7 at the same four models. Its score above the Ansatz's goes from 919 ± 16 to 882 ± 21 nats (791 ± 19 if only the center is moved), and on the planes drawn here the re-centered Gaussian is further off, not closer. So re-centering removes a quarter of the offset and 4 to 14% of the score.

### Soft-direction planes (MSE model): the Ansatz against the best Gaussian for each slice

Take a typical low-loss model of the MSE landscape, find the directions in which loss + prior is softest at it, and draw the landscape on the plane of two of them. Neighborhood size 0.032, 65,498 contexts. The post's header picture and its comparison picture are two of these planes.

![Six planes through typical models of the MSE landscape along their softest directions: crescent, ring, two wells at beta = 3,000; boomerang, two wells and an Ansatz failure at beta = 30,000](figs/mse_crescent_gallery.png)

*Blue: true landscape on the plane, contours 0.5, 2 and 4.5 nats above its minimum. Green: the Ansatz, same levels above its own minimum. Dashed: the best Gaussian for the slice (1, 2, 3 standard deviations). Orange cross: the model the plane passes through. Axes: prior standard deviations. Numbers in the titles: KL divergence from the true slice, in nats, between densities normalized on the plane. The header picture is the model of the top middle panel on its softest and second-softest directions: best Gaussian for the slice 1.15 nats, Ansatz 0.42.*

| $\beta$ | Run | Planes | Best Gaussian for the slice (nats per plane) | Ansatz (nats per plane) | Gaussian-process-like Ansatz (nats per plane) | Model above the plane's minimum (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| 3,000 | first | 12 | 0.01–1.41; above 0.2 on 7 | 0.02–0.73 | 1.1–9.6 | 17–44 |
| 30,000 | first | 12 | 0.20–2.58; above 0.9 on 6 | 0.29–0.49 on 6; 0.80–1.84 on 4; 3.5 and 10.1 on 2 | 0.7–8.6 | 44–88 |
| 3,000 | second | 24 | above 0.2 on 15 | within 0.5 on 21, within 1.0 on 23; largest 1.37 | worse than the Ansatz on 23 | |
| 30,000 | second | 24 | 0.01–2.14; above 0.2 on 14 | within 0.5 on 15, within 1.0 on 19; largest 2.42 | 0.8–7.0; worse than the Ansatz on 22 | 33–90 |

*Columns 4 to 6: the KL divergence from the true slice to that approximation's slice on one 2-dimensional plane, in nats; ranges are over the planes of that row. A slice is not a marginal. Second run: new chains and a fit restarted from the prior, 8 models per temperature and 3 planes each.*

- **$\beta$ = 3,000.** Crescents, two separate wells, and rings around the model. In the first run the Ansatz follows all 12 planes to within 0.73 nats and beats the best Gaussian for the slice on each of the 7 planes that are clearly not Gaussian.
- **$\beta$ = 30,000.** Mostly two or more wells. In the first run the Ansatz has the right wells with roughly the right weights on 6 planes, misweights them on 4 and fails on 2. That run's fit used an approximate curvature formula (next section); with the corrected fit of the second run no plane of the 48 is more than 2.4 nats off.
- **Where the slice is clearly not Gaussian,** the Ansatz is the better of the two on 19 of 27 planes of the second run. Where the slice is nearly Gaussian, the slice's own Gaussian is usually better (by 0.1 to 0.75 nats at $\beta$ = 30,000), the usual price of one global fit against a fit to that slice alone.
- **What these directions are.** Each soft direction sits mostly on one or two neurons, about half in the neuron's incoming weights and half in its readout. All of its negative curvature comes from the product of the two: curvature along the incoming part alone and along the readout part alone is positive, and the cross term is negative. In 8 of 12 directions the incoming part lies along the input direction that separates sentence ends (a period or a line break) from other contexts, cosine 0.6 to 0.9. So the rings and crescents are the geometry of a product: how strongly one neuron responds to sentence ends, times what it writes. That is the structure the Ansatz treats exactly, and no Gaussian can bend with it. The grey notes on the header picture come from this reading.
- **Caveats.** The plane is chosen at the model, so the model is not a typical point of its plane: it sits 17 to 90 nats above the plane's minimum, at the center of the ring or on the ridge between wells (18 and 31 nats on the two planes of the post's comparison picture). Wells on a slice are not shown to be separate basins. Both runs use the same contexts.

### The post's score picture with the single Gaussian drawn in

![Summed KL of each approximation to the posterior, MSE model, two runs, with the single Gaussian](figs/mse_scores_two_runs.png)

*As in the post, with the single Gaussian of the tables (red squares), not the optimized one. It is worse than the Gaussian-process-like Ansatz in the wide neighborhood and better in the main one.*

## How the Gaussian on $W$ is fitted, and the second run

**The fit.** Without posterior samples, by natural-gradient steps on $D_{KL}(q,p)$ for the $W$ marginal, with the readout integrated out exactly. In the main neighborhood this converges in 5 to 8 steps. In the wide neighborhood the expected curvature under a prior-wide Gaussian has negative directions and the iteration needs a safeguard: the precision is kept at or above the prior's, so no direction of $W$ is wider than the prior.

**The curvature formula.** Each step uses the expected curvature of the $W$ marginal under the current Gaussian. The first fits computed one term of it (the covariance, over the readout, of the part of the energy that is quadratic in the readout) inside each neuron's block of weights only. In the wide neighborhood that is wrong along some directions that involve several neurons, and the fit became too wide there. For the MSE model the exact curvature has a closed form, because the output curvature is the same for every context:

| Neighborhood, $\beta$ (MSE model) | Fit objective, approximate / exact formula (nats) | Ansatz score $J$, approximate / exact formula (nats) |
| --- | --- | --- |
| 0.010, 30,000 | 6,378 / 6,376 | 18.5 ± 1.9 / 14.7 ± 1.8 |
| 0.032, 3,000 | 6,785 (not converged) / 6,760 | 96 ± 3 / 71 ± 2 |
| 0.032, 30,000 | 21,850 / 21,475 | 957 ± 13 / 335 ± 5 |

*Fit objective: D_KL(q,p) on the W marginal up to a constant; lower is better. Both fits scored on the same posterior samples; ± is one standard error.*

With the exact formula no direction has curvature below 0.96 of the prior's before the safeguard, so the safeguard changes almost nothing. The first row of the post's score table, (0.010, 3,000), still uses the approximate formula in both runs; the other three rows use the exact one. No exact formula is implemented for the true loss.

**The second run.** New chains, a fit started from the prior with another seed (the first started from the eNTK Gaussian), and new scoring draws, on the same contexts. Each run's fit was also scored on the other run's chains:

| Neighborhood, $\beta$ (MSE model) | Fit 1 on chains 1 (nats) | Fit 2 on chains 2 (nats) | Fit 1 on chains 2 (nats) | Fit 2 on chains 1 (nats) | Fit objective, fit 1 / fit 2 (nats) |
| --- | --- | --- | --- | --- | --- |
| 0.010, 30,000 | 14.7 ± 1.8 | 16.7 ± 1.5 | 16.3 ± 1.6 | 17.1 ± 2.0 | 6,376 / 6,376 |
| 0.032, 3,000 | 71.1 ± 2.3 | 74.9 ± 2.9 | 74.9 ± 3.0 | 74.7 ± 2.7 | 6,760 / 6,760 |
| 0.032, 30,000 | 335.3 ± 4.9 | 344.8 ± 6.8 | 341.6 ± 6.7 | 343.2 ± 5.5 | 21,475 / 21,475 |

*Ansatz score J, totals over all 33,024 weights, ± one standard error from 16 + 16 points. Agreement between chains (largest split R-hat over 513 per-neuron norms) is 1.01 to 1.02 in the first two rows and 1.11 in the third, the same in both sets of chains.*

## How much the result depends on the sample of contexts (MSE model)

The MSE scores in the post use one fixed set of 65,498 contexts. Two things were measured: what the one posterior says about its own dependence on the sample, and what happens when the whole pipeline (chains, fit, score) is repeated on fewer contexts and on a disjoint set.

**From the one posterior at 65,498 contexts.**

| Experiment (neighborhood size, $\beta$) | $\bar F$ (nats) | $V$ (nats) | $V/2$ as share of $\bar F$ | Spread of $\bar F$ between samples, contexts taken as independent (nats) | The same from blocks of 256 to 4,096 neighbouring contexts (nats) | Ansatz $D_{KL}(q,p)$ (nats) |
|---|---|---|---|---|---|---|
| (0.010, 30,000) | 6,367 | 9.6 | 0.07% | 6.3 | 26 to 33 | 9.1 |
| (0.032, 3,000) | 6,723 | 9.5 | 0.07% | 6.3 | 25 to 32 | 36.7 |
| (0.032, 30,000) | 21,298 | 58.1 | 0.14% | 17.0 | 64 to 84 | 168.1 |

*Totals over all 33,024 weights. V = (β²/n) × (average over contexts of the posterior variance of that context's loss). To first order, V is β times the gap between the loss on fresh contexts and on the sample, and the reduced free energy at this sample size sits V/2 below its infinite-data value. "Spread" is one standard deviation of the reduced free energy over the choice of sample; neighbouring contexts come from the same stories, so the block version is the one to use (65,498 contexts are worth about 4,000 independent ones).*

**Repeating the pipeline on other samples.**

| Experiment | Contexts | $\bar F$ (nats) | Ansatz score $J$ (nats) | $J / D_{KL}(p,\pi)$ | Gaussian-process-like $J$ (nats) | Single Gaussian $J$ (nats) | $V$ (nats) | Held-out gap (nats) | $\bar F - \bar F_{65{,}498}$, measured (nats) | The same, predicted from the 65,498 posterior (nats) |
|---|---|---|---|---|---|---|---|---|---|---|
| (0.010, 30,000) | 4,096 | 6,179 | 19.1 | 0.80% | 1,782 | 763 | 141 | 158 | −188 | −189 |
| | 16,384, set A | 6,253 | 17.6 | 0.74% | 1,801 | 750 | 36.8 | 51 | −114 | −114 |
| | 16,384, set B (disjoint from A) | 6,388 | 17.3 | 0.70% | 1,855 | 762 | 38.1 | 41 | +21 | +21 |
| | 65,498 | 6,367 | 16.7 | 0.68% | 1,828 | 752 | 9.6 | | | |
| (0.032, 3,000) | 4,096 | 6,545 | 82.6 | 2.8% | 3,063 | 4,797 | 141 | 163 | −178 | −175 |
| | 16,384 | 6,615 | 75.8 | 2.5% | 3,100 | 4,746 | 36.8 | 55 | −108 | −108 |
| | 65,498 | 6,723 | 74.9 | 2.5% | 3,134 | 4,827 | 9.5 | | | |
| (0.032, 30,000) | 16,384 | 20,956 | 346 | 3.0% | 12,948 | 20,853 | 225 | 281 | −342 | −335 |
| | 65,498 | 21,298 | 345 | 3.0% | 13,193 | 20,615 | 58.1 | | | |

*Totals over all 33,024 weights; same β and same loss function at every sample size. J is the sum of the two KL divergences between the approximation and the posterior of that sample; statistical error 1.4 to 1.6 nats in the first experiment, 3 in the second, 7 in the third. "Held-out gap" is β × (loss on the contexts outside the sample minus loss on those inside), after subtracting the same difference for the 65,498 posterior, which removes the difference in difficulty between the two sets of contexts; to first order it equals V. The last column is second-order perturbation theory from the single 65,498 posterior: (mean − half the variance) of β × (loss on the subset − loss on all contexts).*

**A Gaussian on $W$ from one sample, scored on another** (the readout is re-solved on the target's contexts):

| Experiment | Fitted on → scored against the posterior of | $J$ (nats) | $J$ of the target's own fit (nats) |
|---|---|---|---|
| (0.010, 30,000) | set A → set B, and B → A | 36.9, 38.1 | 17.3, 17.6 |
| | set A → 65,498, and B → 65,498 | 24.8, 22.8 | 16.7 |
| | 4,096 → 65,498, and back | 52.3, 54.0 | 16.7, 19.1 |
| (0.032, 3,000) | 16,384 → 65,498, and back | 85.4, 89.0 | 74.9, 75.8 |
| | 4,096 → 65,498, and back | 109, 118 | 74.9, 82.6 |
| (0.032, 30,000) | 16,384 → 65,498, and back | 387, 405 | 345, 346 |

*The excess over the target's own fit goes as the difference of one over the sample sizes: 35 for 4,096 against 65,498, 6 to 9 for 16,384 against 65,498, 20 for two disjoint sets of 16,384. By the same rule two disjoint samples of 65,498 would give about 5; that case was not run.*

What this shows: the quality of the approximation does not depend on the sample size or on the sample; the landscape itself depends on the sample mostly through which contexts happen to be in it (a shift of the mean loss), and that dependence is predicted to a few nats by perturbation theory. The first 16,384 contexts of the file behave like independent draws and the next 16,384 do not, so the file is not homogeneous in order; the block-based spread above already includes this.

## What is not established

- **One trained model, one block.** Everything is for the last MLP block of one LayerNorm-free fine-tune of TinyStories-1M, with every other weight fixed.
- **The population check is at one temperature.** For the true loss it was done at $\beta$ = 3,000 in the main neighborhood only. For the MSE model, fresh contexts at the full sample size were not run; the dependence on the sample is from subsets and one disjoint set of 16,384.
- **The second runs reuse the same 65,498 contexts.** They test the sampling and the fit, not the dependence on the sample. The true-loss rows were not repeated independently.
- **Wide neighborhoods.** The fits of the Gaussian on $W$ there are stationary points of a constrained iteration, reached from two starting points, not proven optima. Chains started at the trained weights and at draws from the prior agree in $\beta\cdot L$ to better than 1%; agreement between chains was checked per neuron and on no other function.
- **Slices.** "Ellipses at typical points" is shown for families of planes (256 neurons, a few samples per experiment), not for all planes. The lowest-curvature search that finds rings and wells at size 0.032 was not run in the main neighborhood, and wells on a slice are not shown to be separate basins.
- **The single Gaussian.** The optimized full Gaussian exists for the MSE model only and minimizes one of the two KL directions. For the true loss the single Gaussian was re-centered, not optimized.
- **Readings, not tests.** The entropic shift of each neuron's center away from the trained weights, and the interpretation of the soft directions as "response to sentence ends times what the neuron writes", are readings of the measurements.
