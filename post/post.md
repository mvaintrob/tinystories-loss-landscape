# The local loss landscape of TinyStories

## Introduction

An idea that needs little defending in these parts is that understanding the (local) *loss landscape* of a model is important for interpretability. Here by loss landscape I mean (more or less) the *level set*[^1]

$$
V_{\epsilon}\subset\mathbb{R}^P
$$

in weight space $\mathbb{R}^P$ of weights $\theta\in \mathbb{R}^P$, for which the associated model performs well (attains surplus loss below some $\epsilon$) on a learning task. "Local" means in the neighborhood of a fixed trained weight $\theta^*$. The distribution of weights $\theta \in V_\epsilon$ in the level set, and statistical properties of models associated to these weights, provide a set of tools for linking learning and generalization properties with methods from statistics and statistical physics.

![A two-dimensional slice of the loss landscape: a ring-shaped valley, open on one side, with the closed-form approximation following it](figs/header_ring_softest.png)

***A "maximally curved" slice of the landscape this post is about.** Blue: the true landscape on a two-dimensional plane, with contours 0.5, 2 and 4.5 nats above its minimum on the plane. Green: the same slice of the closed-form approximation. The plane passes through one typical low-loss model (orange cross) along the two directions in which the landscape is flattest; axes are in prior standard deviations. This is the MSE model in a wider neighborhood than the main model we discuss (size 0.032, $\beta$ = 3,000). Along random directions the same landscape is an ellipse and the fit is better. We note the (somewhat boring) semantic interpretation of the weight directions (responding to sentence endings) in grey.*

In this post I give a *closed-form* (I'll explain below) statistical approximation for the loss landscape of a small trained transformer. I work with the loss landscape within a single MLP block (this is two chained matrices varying simultaneously with a nonlinearity in the middle; all other weights are set to their trained value), and here I only do this for the last MLP block, in a version of the model with LayerNorm removed (following [Apollo Research's recipe for GPT-2](https://arxiv.org/abs/2409.13710)). Here we see that the loss landscape can be replaced by a simple distribution which can be sampled "in closed form" (without Monte Carlo methods), in a way that recovers a significant majority of the *reduced free energy* (an invariant related to the volume, which controls generalization). Over a range of regimes the closed-form distribution captures more than 99% of the reduced free energy (about 94% in the widest neighborhood I scored).[^2] The approximation is not dependent on finite data: it is equally good at every dataset size I tried, and it continues to hold for the infinite-data landscape.[^3]

The approximation is a surprisingly simple probability distribution on the two weight matrices of the MLP block. Embedding weights ($W$ in the post) are drawn from a Gaussian. Given $W$, the readout weights $A$ are drawn from a second Gaussian whose mean and covariance are computed from $W$; for a squared loss this is exactly Bayesian linear regression on the block's activations. The result is not a Gaussian in $(W, A)$ jointly, and that is the point: the readout re-solves itself for every draw of $W$.

I am excited by this result: it is the first time I feel like we can actually *sort of understand* the high-dimensional local landscape of a neural net in the wild, to any interesting degree of accuracy (albeit a small neural net and just one block). These experiments imply that at least in this setting, we can efficiently describe (to good precision) the set of all models (differing from the trained one only in this block) that attain good loss on the TinyStories dataset simultaneously (low loss up to some loss cutoff, and restricted to some finite-radius basin). A set of ideas from learning theory suggests that *interpreting* this landscape may in fact be easier, or at least more fundamental than interpreting a single model corresponding to a single weight $\theta$ in this landscape: if we understand the set of all models with good loss, then we can separate fundamental circuits/ features/ etc. from spurious or random phenomena.

The main takeaway I am excited about here is: **it is possible to describe the local loss landscape of a layer of an empirical transformer model with nontrivial fidelity in a suitably elementary way**. This points to neural net local loss landscapes being particularly nice (and in some sense *simple*) compared to what we expected. 

Most of the discussion here is for a regime of networks in a relatively small neighborhood of the trained model, equal to about half of the model's initialization scale (the scores go up to 1.6 times that scale, and the pictures of slices up to 16 times). 

A few takeaways from the landscape seen in these experiments (stated heuristically here; the precise versions, with numbers, are in "Precise statements" in the companion appendix):

* Networks drawn from the approximation are *functional networks*: they get a very similar average loss (and other statistical averages) as networks sampled from the true landscape. (In physics terminology, they look in many ways like an *effective theory*.)
* The neurons that are most constrained by the weight landscape (counting a neuron's incoming and outgoing weights together) are the ones whose removal hurts the model most (rank correlation 0.91 for the MSE loss, 0.74 for the true loss). 
* Different neurons, and different clusters of directions within neurons, are close to independent pair by pair[^4] (the many weak couplings do add up; see "Precise statements" in the companion appendix. The emergent entropy from weak couplings is also related to a statistical physics link).
* Insofar as neurons do correlate, pairs of neurons are most coupled when they write in the same direction, not when they fire on the same inputs. 
* In the main neighborhood, along the directions I examined, we do not find any structure that looks like (non-"minimal") singularities; in the wider neighborhood a few directions show ring-shaped and two-lobed slices[^5]. The landscape we see behaves heuristically like a "blob" of varying thickness centered on a curved but non-singular manifold of minima.
* The loss landscape is not as well-approximated by a single quadratic function (i.e. a "Gaussian landscape") in any of the interesting regimes I looked at. Instead we need to track nonlinear interactions between weights at neighboring layers, which "curve" the part where the landscape is flat. Note that the type of coupling we see would be capable of producing conical singularities if a certain matrix of activations had approximately low rank – it just happens not to produce them in practice here.

For the last point, we can see the failure of a full (jointly) Gaussian Ansatz below. Here are two 2-dimensional slices of one of the models we look at, selected to have maximally interesting geometric structure: each passes through a typical low-loss model along two low-curvature directions. Blue is the level set of the loss (MSE here) and green is the slice of our closed-form Ansatz (fit to the entire roughly 30,000-dimensional space). Dashed ellipses are the best Gaussian for that slice alone, which is the most that any quadratic (i.e. Gaussian) replacement could achieve on it. More examples of slices, and the comparison with a single Gaussian fitted to all the weights, are in the companion appendix ("The single Gaussian").

![Two slices of the MSE landscape through typical models, a ring and two separate wells: the Ansatz follows both, the best Gaussian for each slice cannot](figs/compare_ring_softest_twowells.png)

***Left: the ring of the picture above. Right: two separate wells.** KL divergence from the true slice: best Gaussian 1.15 and 1.09 nats, Ansatz 0.42 and 0.04 nats. The model the plane passes through (orange cross) sits 18 and 31 nats above the plane's minimum, because the plane was chosen at that model; see the companion appendix for this and the other caveats. Grey notes along the axes: what moving along each direction does to the neurons it mostly involves.*

In this post I'll explain the method, how we can measure agreement, and what I think it means. I am also writing a separate post about the real reason I spent time doing this: the method here is inspired by *field theory* (in particular a certain version of mean field theory), and it points to a particular field-theoretic regime that the TinyStories landscape seems to approximately inhabit (a renormalized version of mean field theory in a large-data limit). The present post has (essentially) no physical theory and instead introduces the question, and the result.

## A note on population loss vs. sample loss

In *learning theory* (singular learning theory in particular) it matters whether a loss landscape comes from a *finite-sample* average loss or from the population loss. For a neural net trained on text data it is difficult to even formalize the population loss, but it is not difficult to check whether a result depends on the sample. Here we check that the quality of the approximation is stable to resampling the data and to changing the size of the dataset, all the way to an effectively infinite dataset (where each minibatch is a fresh sample). So the results for the true loss are about the *population* loss landscape, at a finite "cutoff" or *temperature* $\epsilon$ (the infinite-data check itself was run at one temperature). A landscape computed from a small sample is itself a noisy copy of the population one; how noisy, and what exactly was checked, is in "Precise statements" in the companion appendix.

![The same planes of the landscape as the number of contexts grows](figs/pool_stab.png)

*The same twelve planes of the landscape, recomputed on larger and larger datasets, from 4,096 contexts (lightest) to two million (black). The curves stop moving visibly at about 260,000 contexts.*

## Approximating a loss landscape

What does it mean to have a *closed-form* approximation of a loss landscape? In some sense we already have a nice expression for the loss landscape of a neural net: given any weight parameter $\theta$, we can explicitly compute the loss $L(\theta)$ relative to some fixed training dataset, and then we can check if this loss is above or below the cutoff $L^*+\epsilon$ ($\epsilon$ plus the reference loss). If $L(\theta) < L^* + \epsilon$ we say $\theta\in V$ ("in the landscape") and $\theta\notin V$ otherwise. However if we want to *sample* a weight $\theta\in V$ this is much harder. One method that always works is to start picking weights $\theta$ at random until we find one that is in $V$ (i.e. has low loss), but on a high-dimensional space it would take astronomically many samples (specifically in our examples, over $10^{400}$) to find even one such sample. There are ways to make such direct sampling more efficient, but these behave more like machine learning methods (taking an analog of noisy gradient steps) rather than as nice random number generators, and thus are not considered closed-form.

Nevertheless for certain distributions it is possible to find samples more directly, by running a "closed-form" sampler that directly transforms a simple set of random variables (like a random number drawn from an interval).

### Boltzmann distributions

From here on out we will replace our uniform distribution on the "hard-cutoff" level set $V_\epsilon = \{\theta\mid L(\theta)-L^*<\epsilon\}$ by a *Boltzmann distribution*[^6]. These tend to be better-behaved and easier to sample. The Boltzmann distribution is defined as the unique probability distribution on a space (or a basin in the space) satisfying $P(\theta) \sim \exp(-\frac{1}{\epsilon} [L(\theta)-L^*])$, where the proportionality constant implicit in the $\sim$ symbol is determined by the condition that probability distributions integrate to $1$. Here weights with loss between the reference loss $L^*$ and $L^*+\epsilon$ are assigned weights between $1$ and $1/e$ (so "order of one"), and as $L(\theta)$ goes further from $L^*$ the probability goes to $0$; thus the distribution is a smoothing of the hard cutoff function, $P(\theta) = \chi[L(\theta) - L^*<\epsilon]$, the uniform distribution on the level set we discussed before. Note that it is conventional to use $\beta$ for the inverse temperature constant $\frac{1}{\epsilon}$ and the $\exp(-\frac{1}{\epsilon}L^*)$ term can be incorporated into the proportionality constant implicit in the $\sim$ symbol. So an equivalent and more standard version of the Boltzmann distribution is

$$
P(\theta)\sim\exp(-\beta L(\theta)).
$$

In the experiments the basin is a Gaussian weighting $\pi(\theta)$ (the *prior*) centered on the trained weights, with a width that we vary (the "neighborhood size"), so that $P(\theta) \sim \pi(\theta)\exp(-\beta L(\theta))$.

The resulting distribution at finite data is also one that appears in analyzing Bayesian learning, so when in learning theory we study this Boltzmann distribution it is sometimes called Bayesian learning. Note (from the previous section) that here we treat the dataset size as effectively infinite[^7], and loss $L(\theta)$ is always average loss (it is not scaled by the dataset size as in standard Bayesian learning contexts, though $\beta$ can absorb such factors).

### Closed-form distributions

With the canonical formalism in hand, we can now give examples of distributions which can be "sampled in closed form". One standard example is the quadratic loss model, associated to the quadratic loss function $L(\theta) = \frac{1}{2}\theta^T H\theta$ for $H$ a positive-definite symmetric matrix. The associated probability distribution for inverse temperature $\beta$ is the *Gaussian* distribution $\mathcal{N}(0, (\beta H)^{-1})$, which can be sampled easily. Many other distributions that can be sampled in closed form are built from Gaussians. For example we can define a probability distribution $P(\Sigma, \theta)$ by first sampling a kernel in some closed-form way (for example, a diagonal matrix with entries uniformly sampled from the interval $\Sigma_{i, i}\sim[0.5, 2]$) and then sampling $\theta$ from the resulting diagonal Gaussian $\mathcal{N}(0,\Sigma)$. Here we can explicitly write down an energy function $U(\Sigma, \theta)$ such that the associated Boltzmann distribution is $P(\Sigma, \theta)$ but this doesn't make the distribution closed-form: what makes it closed-form is that we can write out a program that uses a finite set of random sources combined with deterministic functions to sample the distribution. The program looks like:

> Sample $\Sigma_{i,i}$ from $[0.5, 2]$ for each $i = 0, \dots, d-1$. Then sample $\theta_i$ from the Gaussian $\mathcal{N}(0, \Sigma_{i,i})$ for each $i$.

This takes a total of $2d$ draws of a random number and deterministically transforms them to produce a sample of the total distribution. More generally, closed-form random variables are usually ones that can be produced by chaining together some series of simple closed-form distributions (like Gaussians) and using the result at each stage to define the distribution at the next level. This view of distributions is in some sense "dual" to the Boltzmann or Bayesian-learning view: the Boltzmann view gives us an oracle that computes the probability of a fixed parameter $\theta$, up to a normalizing factor; the closed-form distribution language, conversely, lets us quickly find "generic" samples from the resulting distribution. The interplay between these two pictures is the fundamental question in statistical physics (both classical and quantum).

Since we are only approximating the loss landscape it is possible to cheat here and (essentially) write down your favorite sampler as a "closed-form" probability distribution. Thus a restriction for us is that we are explicitly looking for a *particularly simple* distribution, that in some sense remembers information about the geometry, and doesn't involve taking too many steps. The type of structure we want here is (to some extent) of a "know it when you see it" variety, somewhat similar to the notion of a "mechanistic" or "sampling-free" way of predicting data averages in ARC's [Competing with Sampling](https://www.lesswrong.com/posts/XdQd9gELHakd5pzJA/arc-progress-update-competing-with-sampling) work. A nice consequence of our work, in particular in the MSE loss setting (see section on "two models" below) is that (once fitted), the Ansatz allows producing millions of random posterior samples much more cheaply (in settings where the posterior and Ansatz have good agreement).

### What is meant by a closed-form model being "close" to the truth?

In practice, what often happens is that instead of having an exact closed-form expression for the loss, we have an approximation. So in this case we assume that we have two distributions: $p(\theta) \sim \pi(\theta)\exp(-\beta L(\theta))$, the actual landscape (which we will also call the *posterior*, its name in Bayesian learning), and $q(\theta)$, the "Ansatz" which we assume can be sampled in closed form (Gaussian, etc.). What does it mean for $q$ to be a good approximation for $p$? Well, there are various ways to try to gauge this, depending on which properties of the probability distribution we care about.

1. One way, coming from physics, is to look at statistical averages (observables in physics). Here the observation is that if $\theta$ is a high-dimensional weight parameter, then what we care about is probably some lower-dimensional property of the underlying model. For example its loss on a test (data, label) entry $(x,y)$, or the average test loss, or the covariance of two such variables, etc. We can say that $q$ is a good *effective model* of $p$ if, viewed as a probability distribution, it has the right statistical averages (expectations, variances, and so on) for the measurements we care about.
2. The second thing we might care about - and this is particularly important for learning-theoretic contexts - is whether $q$ "explains the free energy" of $p$. Every distribution $q$ has its own reduced free energy, $\bar F_q = D_{KL}(q,\pi) + \beta\,(E_q[L]-L^*)$. It satisfies $\bar F_q - \bar F = D_{KL}(q, p) \ge 0$: no distribution does better than the true landscape, and the KL divergence from the Ansatz to the landscape is, heuristically, free energy that the Ansatz fails to explain. This is our main measure of fit, quoted as a fraction of $\bar F$. Both directions of the KL divergence can be turned into bounds. Write $g = \log(q/\pi) + \beta\,(L - L^*)$. This is a function we can evaluate at any $\theta$ when $q$ is closed-form. Then $\bar F_q = E_q[g]$, and since neither KL divergence is negative, $E_p[g]\le\bar F\le E_q[g]$: an interval whose width is exactly the sum of the two divergences, $J = D_{KL}(q,p) + D_{KL}(p,q)$. The upper end can be computed from just (cheap) draws of the Ansatz, and the lower end needs (usually more expensive) samples of the true landscape, from long Monte Carlo runs. Thus the reduced free energy that the Ansatz fails to explain is at most the symmetrized divergence $J$.

## The landscape: empirics

We study one MLP block of a small language model under two losses. The **CE model** uses the cross-entropy loss the network was trained on (the "true loss" below). The **MSE model** uses a quadratic loss that penalizes a perturbed model for mean square error away from the trained output. In both, in the regimes of interest, the Ansatz described below leaves less than 1% of the reduced free energy unexplained. The next three subsections are setup and can be skimmed; the results start at the table that follows them.

### The TinyStories landscape

The network is TinyStories-1M, a small language model trained on short children's stories, finetuned to remove LayerNorm by the recipe linked above. We vary only the two matrices in the last MLP block and keep every other weight at its trained value. On an input string $x$ the block reads the residual stream $h(x)\in\mathbb{R}^{d}$ and adds

$$
r(x)=A\,\sigma\big(Wh(x)\big)
$$

back into it, where $W$ is a $d_\text{MLP}\times d$ matrix, $A$ is a $d\times d_\text{MLP}$ matrix and $\sigma$ is the activation function ($d=64$, $d_\text{MLP}=256$; with the bias, 33,024 weights). The basin is a Gaussian around the trained weights $\theta^*$ with the same standard deviation for every weight, 0.010 in the main neighborhood.

### Two models: cross-entropy and MSE

The **CE model** has the original loss: the network's next-token cross-entropy, averaged over $N$ inputs (contexts: a position in a story together with the text before it). The **MSE model** replaces it by the squared distance between the block's output and the trained block's output on the same inputs,

$$
L_\text{MSE}(\theta)=\frac{c}{2N}\sum_{n=1}^{N}\big|r_n(\theta)-r_n(\theta^*)\big|^2 ,
$$

with $c$ a fixed constant.[^8] This is the setting of the standard analysis of two-layer networks with squared loss: for a fixed $W$ the readout $A$ is a linear regression.

### The approximation model

We use a pretty naive closed-form approximation of the posterior: we essentially inductively replace each layer of the MLP by a Gaussian. The end result is not a joint Gaussian but rather "inductively Gaussian". So the distribution on the incoming weight matrix $W$ is Gaussian:

$$
W\sim\mathcal{N}(\mu_W,\Sigma_W).
$$

And the *conditional* distribution on the readout matrix $A$ is Gaussian:

$$
q(A\mid W)=\mathcal{N}(\mu_A(W),\Sigma_A(W)).
$$

So having randomly drawn the incoming weights $W$, the readout $A$ is drawn from a Gaussian distribution $\mathcal{N}(\mu_A(W), \Sigma_A(W))$ with a mean and variance that depend on $W$. We fit this Ansatz in both models above. The MSE model makes this sequentially-Gaussian analysis particularly simple: once we have fixed a probability distribution $p_W$ on $W$ and chosen a sample $W$, the induced loss on $A$ is quadratic and the distribution on $A$ is a closed-form *regression* problem. (E.g. we can write the variance as

$$
\Sigma_A(W)=\left(\sigma_\pi^{-2}I+\beta c\,\mathbb{E}_{x}\,z(x)z(x)^{T}\right)^{-1},
$$
with the expectation over the data distribution, $z=\sigma(Wh(x))$ the post-activation and $\sigma_\pi$ the standard deviation of the basin.) This is fully analogous to the standard analysis of 2-layer neural nets with *MSE* loss (where the loss is the $L^2$ distance between the function implemented by the net and the target function).

If we instead want to analyze the cross-entropy loss, approximating the distribution in a closed-form way is a bit trickier: we need to quadratically approximate the induced loss on $A$ given $W$ in a way that has some "closed-form" structure. We do this both in a "more honest" way, where the Gaussian on $A$ is a deterministic function of $W$ computed with a single matrix inversion, and in a "slightly cheap" way where we find the best quadratic approximation by applying two or three iterations of Newton's method, followed by a few rounds of averaging the curvature over the Gaussian itself (technically closed-form – as it doesn't require any additional MCMC sampling – but a bit on the "sort of a bit like learning" side). The headline numbers use the cheap way. The honest way has about three times as much unexplained free energy: 1.3% of the reduced free energy vs. 0.4% in the experiment where both were scored. In both cases the (unconditional) Gaussian on $W$ is itself found by an optimization over kernels.

Code and result files are in [this repository](https://github.com/mvaintrob/tinystories-loss-landscape); the precise statements and extra analyses are in the [companion appendix](https://github.com/mvaintrob/tinystories-loss-landscape/blob/main/post/appendix.md). The upshot, for the last MLP block with the true loss: at the main neighborhood size the Ansatz leaves 0.3-0.9% of the reduced free energy unexplained as $\beta$ goes from 3,000 to 30,000, and at a neighborhood three times wider it leaves 6%. Another thing we check is a distinction between the posterior and a local "lazy learning" prediction where we assume $W$ doesn't learn (i.e. stays at its prior) and we fit only the distribution of $A$ given $W$ (a Gaussian-process-like or "lazy" Ansatz). This leaves 7-34% of the reduced free energy unexplained, depending on the regime.

| Neighborhood (s.d. per weight) | $\beta$ | Contexts | Loss, trained / sampled (nats per token) | $\bar F$ (nats) | Ansatz, unexplained (nats; share) | Gaussian-process-like Ansatz, unexplained (nats; share) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.010 | 3,000 | 65,498 | 2.016 / 2.245 | 945 | 3.0; 0.3% | 65; 7% |
| 0.010 | 10,000 | 65,498 | 2.016 / 2.136 | 2,086 | 11.2; 0.5% | 295; 14% |
| 0.010 | 30,000 | 65,498 | 2.016 / 2.044 | 3,390 | 29.6; 0.9% | 1,156; 34% |
| 0.010 | 3,000 | 16,384 | 2.080 / 2.243 | 818 | 3.4; 0.4% |  |
| 0.032 | 300 | 1,024 | 2.030 / 3.13 | 862 | 53; 6% | 184; 21% |

*Units: nats, totals over all 33,024 weights, except the loss column. "Unexplained" is the KL divergence from the Ansatz to the landscape, i.e. the Ansatz's reduced free energy minus the true one; the share is that divided by $\bar F$. Each row is one fit and one set of Monte Carlo chains. Empty cells were not measured.*

## Some graphs

![Share of the reduced free energy left unexplained by the Ansatz and by the Gaussian-process-like Ansatz, per experiment](figs/fbar_unexplained.png)

We use the KL divergence from the Ansatz to the posterior, $D_{KL}(p_\text{Ansatz}, p_\text{posterior})$, as the measure of "having reconstructed the posterior probability well". This is the direction that is cheap to compute, up to a constant, for a closed-form Ansatz. We optimize this measurement when fitting the Gaussian $\Sigma_W$ on $W$. In principle, this unidirectional KL can miss parts of the loss landscape, since it stays small if $p_\text{posterior}$ has a large-entropy basin somewhere where $p_\text{Ansatz}$ assigns very low probability. So for the optimized Ansatz we also measure the KL divergence in the opposite direction, using samples of the true posterior from long Monte Carlo runs; together the two pin the true reduced free energy to an interval of width their sum (see "What is meant by a closed-form model being 'close' to the truth?"). In the rows above the two KL divergences agree to within a factor of 1.5.

**What the landscape looks like: five planes through one sample, main neighborhood.** True landscape against the Ansatz.

![Five planes through a sample of the landscape in the main neighborhood, true landscape against the Ansatz](figs/main16384_main.png)

*The comparison of the Ansatz with a single Gaussian on all the weights is in the companion appendix ("The single Gaussian").*

## The MSE model

The rest of the results are for the MSE model. Here the readout given $W$ is exactly Gaussian, so the Ansatz has a single fitted piece, the Gaussian on $W$, and every score below was measured twice.

### What the landscape looks like

Below are 2-dimensional slices of the MSE landscape for four neighborhood sizes and four temperatures. Each plane belongs to one neuron: it rescales the neuron's incoming weights by $1+s$ and its readout weights by $1+t$, starting from the trained weights. There are 256 such planes, one per neuron, and the picture shows the least Gaussian one in each experiment.

![Least Gaussian rescaling plane per prior width and temperature, plain MSE](figs/mse_grid_nogauss.png)

*The least Gaussian of the 256 planes for each neighborhood size (rows) and temperature (columns), plain MSE. Black: the exact posterior on the plane, with level sets 0.5, 2 and 4.5 nats above the minimum (the 1, 2 and 3 standard deviation contours of a Gaussian).*

In the narrower prior (size 0.010), the landscape restricted to each of these planes is very close to an ellipse, for every $\beta$ from 300 to 300,000. The planes bend more as the neighborhood widens: at size 0.032 and $\beta$ = 30,000 the worst neurons bend by 1.4 to 1.5 valley widths, at size 0.10 every neuron bends, and at 0.32 every plane is a banana along $(1+s)(1+t)=\text{const}$. The banana shapes here are not an effect of the sample: through the trained weights, slices from 65,498 contexts and from a disjoint 262,144 agree to $10^{-4}$ nats or better. So here the sample loss is the population loss, and no Gaussian fits the slice.

These banana slices are planes through the trained weight $\theta^*.$ Interestingly, if we take a plane going through a posterior sample $\theta_0$ rather than $\theta^*,$ the posterior slice looks much more like an ellipse. The picture below shows the same fact from the other side: the posterior's marginals in each neuron's $(s,t)$ coordinates are roughly Gaussian blobs, shifted away from the trained weights.

![Posterior marginals in each neuron's rescaling coordinates, plain MSE, prior s.d. 0.032, beta 30,000](figs/mse_marg_qmse_b30000_g1000.png)

*Neighborhood size 0.032, $\beta$ = 30,000, plain MSE. Dots: posterior samples (8 chains of 160). $s$ and $t$ are the neuron's displacement along its trained incoming and readout weights, as a fraction of their norm. The + is the trained weights.*

Recall that the posterior as a whole is not Gaussian (a Gaussian approximation loses far more free energy; see the scores below). Instead, the non-Gaussianity mainly comes from shifts in the centers of the ellipses as we move the slices in orthogonal directions. (These can be thought of as coupling between different approximately-independent coordinates.)

### Scores

The score is the two KL divergences summed, $J = D_{KL}(q,p)+D_{KL}(p,q)$, between each approximation $q$ and the posterior $p$, measured from 16 posterior samples and 16 draws of each approximation.

| Neighborhood (s.d. per weight) | $\beta$ | Ansatz, run 1 / run 2 (nats) | Single Gaussian, run 1 / run 2 (nats) | Gaussian-process-like Ansatz, run 1 / run 2 (nats) | $D_{KL}(p,\pi)$, posterior against prior, run 1 / run 2 (nats) | Ansatz score as a share of $D_{KL}(p,\pi)$ | $D_{KL}(q,p)$ of the Ansatz as a share of $\bar F$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.010 | 3,000 | 1.0 ± 0.5 / 1.6 ± 0.4 | 68 ± 3 / 73 ± 3 | 146 ± 5 / 141 ± 5 | 277 / 277 | 0.4-0.6% | 0.04% |
| 0.010 | 30,000 | 14.7 ± 1.8 / 16.7 ± 1.5 | 752 ± 12 / 752 ± 13 | 1,812 ± 18 / 1,828 ± 18 | 2,449 / 2,447 | 0.6-0.7% | 0.09-0.14% |
| 0.032 | 3,000 | 71 ± 2 / 75 ± 3 | 4,779 ± 52 / 4,827 ± 49 | 3,141 ± 19 / 3,134 ± 21 | 3,043 / 3,027 | 2.3-2.5% | 0.5% |
| 0.032 | 30,000 | 335 ± 5 / 345 ± 7 | 20,345 ± 184 / 20,615 ± 169 | 13,129 ± 37 / 13,193 ± 39 | 11,661 / 11,669 | 2.9-3.0% | 0.8% |

*Units: nats, totals over all 33,024 weights, on 65,498 contexts; ± is the standard error from the 16 + 16 points. Ansatz: one Gaussian on $W$ times the exact Gaussian readout given $W$. Single Gaussian: the same Gaussian on $W$, readout center linear in $W$, readout covariance fixed (built from the Ansatz, not optimized). Gaussian-process-like Ansatz: the prior on $W$ times the exact readout. $D_{KL}(p,\pi)$ comes from the free energy estimated between draws and posterior samples by acceptance ratios, with no annealing check. Run 1: the first chains, and a Gaussian on $W$ fitted starting from the eNTK Gaussian (the Gaussian obtained by linearizing the network at the trained weights). Run 2: new chains, a fit started from the prior, new scoring draws, the same contexts. Scoring each run's fit on the other run's chains gives 16.3 and 17.1, 74.7 and 74.9, 342 and 343 in the last three rows, so neither the fit's starting point nor the chains move the score by more than its error. The first row's fits (both runs) use an earlier, approximate curvature formula; the other rows use the exact one (companion appendix). Last column: $D_{KL}(q,p)$ alone, about half of the Ansatz score, over $\bar F = D_{KL}(p,\pi) + \beta\cdot(\text{mean loss on the posterior})$ = 1,282, 6,379, 6,721 and 21,291 nats.*

*Two differences from the table of the true loss above. That table gives one direction, $D_{KL}(q,p)$; this one gives the sum of both. And that table's shares are of the reduced free energy $\bar F$; here the reference column is $D_{KL}(p,\pi)$, which is smaller: since the reference loss is zero for these losses, $\bar F = D_{KL}(p,\pi) + \beta\cdot(\text{mean loss on the posterior})$. So the shares of $D_{KL}(p,\pi)$ quoted here are not directly comparable with the shares in that table; the last column of the table above is the comparable one.*

![Summed KL of the Ansatz and of the Gaussian-process-like Ansatz to the posterior, MSE model, four experiments, two runs](figs/mse_scores_two_runs_nogauss.png)

*The scores of the table on a log scale, from the main neighborhood (left) to the wider one (right), for the Ansatz and the Gaussian-process-like Ansatz. Filled markers: first run; hollow: second run. Grey numbers: the Ansatz score as a share of the KL divergence of the posterior from the prior. The picture that includes the single Gaussian is in the companion appendix.*

- **Main neighborhood (size 0.010).** The Ansatz is 1 to 2 nats from the posterior at $\beta$ = 3,000 and 15 to 17 at $\beta$ = 30,000, about 0.5% and 0.6-0.7% of $D_{KL}(p,\pi)$. For the true loss in the same experiments the same score was 7 and 60. The single Gaussian is at 68 to 73 and 752, about the same as for the true loss (97 and 929). The MSE loss makes the readout exactly Gaussian given $W$, and that helps only an approximation that re-solves the readout at each $W$.
- **The single Gaussian of the table is not the best possible Gaussian.** It is built from the Ansatz and not optimized, and in the wider neighborhood it is even worse than the Gaussian-process-like Ansatz (4,800 against 3,100, and 20,000 against 13,000). A Gaussian on all the weights that is optimized for $D_{KL}(q,p)$ scores 596, 2,372 and 10,038 in the last three rows (companion appendix, "The optimized full Gaussian"). That is better than the Gaussian-process-like Ansatz in every row, and still about 30 times the Ansatz's score.
- **Three times wider (size 0.032).** The Ansatz is 71 to 75 nats off at $\beta$ = 3,000 and 335 to 345 at $\beta$ = 30,000, which is 2.3-2.5% and 2.9-3.0% of $D_{KL}(p,\pi)$. That is about 40 times better than the Gaussian-process-like Ansatz, 60 to 67 times better than the single Gaussian of the table and about 30 times better than the optimized Gaussian.

**Every number in the table was measured twice.** The second run has new chains, a fit of the Gaussian on $W$ restarted from the prior where the first started from the eNTK Gaussian, and new scoring draws; the fits reach the same objective to within 2 nats, and the largest difference between the two scores is 1.1 combined standard errors. The Gaussian on $W$ is fitted without posterior samples, using the exact curvature of the $W$ marginal, which has a closed form for this loss. An approximate formula used at first cost 4 nats in the main neighborhood and up to two thirds of the score in the wider one (companion appendix).

### Agreement of statistical observables

While the closed-form Ansatz is trained on KL divergence, it also has reasonable performance as an *effective theory*, tracking observables and correlations between data points.

**Draws from the Ansatz behave like posterior samples.**

| Neighborhood (s.d. per weight) | $\beta$ | Posterior samples (nats per token) | Ansatz draws (nats per token) | Per-neuron-block Ansatz draws (nats per token) | Gaussian-process-like Ansatz draws (nats per token) |
| ------------------------------ | ------- | ---------------------------------- | ----------------------------- | ---------------------------------------------- | --------------------------------------------------- |
| 0.010                          | 30,000  | 2.194                              | 2.195                         | 2.197                                          | 2.226                                               |
| 0.032                          | 3,000   | 3.308                              | 3.314                         | 3.322                                          | 3.758                                               |
| 0.032                          | 30,000  | 2.377                              | 2.381                         | 2.382                                          | 2.549                                               |

*True next-token loss in nats per token, mean over 256 networks and 16,384 contexts. The trained model scores 2.080 on these contexts, and the standard error of each mean is 0.0003 to 0.002. Per-neuron-block Ansatz: the Gaussian on $W$ cut down to one 65 × 65 block per neuron, with the exact readout.*

The agreement goes beyond the mean. The Ansatz agrees with the posterior on which contexts get worse, how much the block's output varies on each context, and which neurons fire more or less often than in the trained model. On all three, Ansatz draws agree with posterior samples as well as two halves of the posterior samples agree with each other (correlations 0.83 against 0.82, 0.998 against 0.998 and 0.84 against 0.80 in the main neighborhood). The Gaussian-process-like Ansatz gives networks that are too noisy, with 30% to 75% too much output variance, and it has the wrong neurons changing their activity. In the wider neighborhood the Ansatz's own draws are slightly too noisy as well (0.004 to 0.006 nats per token).

![Three observables in the main neighborhood: Ansatz draws against posterior samples as networks, information per neuron against importance, and coupling between neurons](figs/mse_observables_main.png)

*MSE model (size 0.010, our default), $\beta$ = 30,000. Top row: the mean over 256 Ansatz draws against the same mean over 256 posterior samples. A dot is a training input (left, middle) or a neuron (right), and the line is $x=y$. Bottom left: one dot per neuron. Bottom middle: one dot per pair of neurons, colored by the overlap of their readout vectors. Bottom right: the share of the summed pairwise mutual information held by the most coupled pairs.*

## Connection with the empirical NTK

The Ansatz is closely related to work of Jennifer Lin on our team, on eNTK and mean field theory (see in particular [this paper](https://arxiv.org/abs/2510.00468) and [this post](https://www.lesswrong.com/posts/XzxKThrf4sD5eefxH/progress-report-deprioritizing-entk-for-feature-1)). In fact for the single-MLP model, the closed-form Ansatz is closely related to a certain "partially integrated" form of the eNTK related to things Jennifer has thought about recently (specifically: in the MSE case we can write down a quadratic, KFAC-flavored approximation of the loss via the NTK). In the main neighborhood this eNTK Gaussian gives nearly the right covariance on $W$ (with a slightly worse score), but not the right center, and it does much worse in the wider neighborhood. The deeper connection between the loss landscape and the neural tangent kernel makes me slightly less surprised about the very strong results of the eNTK-enabled [emergent misalignment mitigation](https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent) by Wuschel Schulz (also at PrincInt).

## Where our method fails

The agreement between our Ansatz and the true model seems to depend more on the radius $r$ controlling the size of the neighborhood ("prior") than on the cutoff $\epsilon$ (equal to $1/\beta,$ and roughly corresponding to the inverse data size $1/n_\text{data}$ in Bayesian learning settings). The examples above are mostly in a neighborhood where each weight coordinate is on the order of $0.01$ away from the trained weight $\theta^*$ ($\theta^*$ itself has coordinates on the order of $0.03$). This good behavior mostly persists half an order of magnitude up, to a neighborhood of standard deviation $0.03$ per weight; but it breaks in balls of size $0.1$ (where single neurons switch between an "on" and an "off" state, so that a single ball contains several wells in a way that affects the entropy; see "Precise statements" in the companion appendix).

## Upshots and further work

At the end of the day we see that in this setting, we can approximately understand the posterior on the last MLP of TinyStories in "closed form" as a Gaussian variable followed by a well-behaved conditionally-Gaussian one. This phenomenon seems to be stable to sliding between $\beta$ = 3,000 and $\beta$ = 30,000 (in that the Ansatz's error remains roughly constant and small in proportion to information in the landscape). However there are two variables that seem to lead to geometrically more interesting (and likely more interpretability-relevant) landscapes. These are:
1. Increasing the radius $r$ of the neighborhood
2. Chaining together many layers of the model.

I am optimistic about both of these. I have done some experiments on #2, looking at a presentation of a loss landscape on two or more layers as a causal chain of Gaussian random variables. While the KL score seems to suffer more for deeper models, there is a regime which seems to be well-modeled by a chain of iterative quadratic loss functions interleaved with regressions. Perhaps surprisingly I think #1 is the more interesting mathematical question, which I expect to be particularly interpretability-relevant. I am hopeful that if we develop a *coarse* (noisy, etc.) model of the more large-scale behavior here, the smaller-radius behaviors can serve as manageable correction terms, perhaps via methods similar to the ones that were developed here. This potentially relates to the [renormalizability agenda](https://www.lesswrong.com/sequences/3fknGqkujhGrnRodA) we have been thinking about at PrincInt.

## Acknowledgments

I want to thank my colleagues Lauren Greenspan and Andrew Mack, Jennifer Lin, Zohar Ringel, Xander Heckett, and Tudor Dimofte for important discussions and useful questions (and all my coworkers for their patience during this pretty slow project).

This work was produced with significant help from AI (Claude and ChatGPT). The writing is mine (other than some of the results section that I summarized from Claude Code).

[^1]: In this introduction I speak about level sets, because they are easier to picture. Everything measured is for the smoothed (Boltzmann) version defined below, and "level set" should be read as shorthand for it.

[^2]: This will be explained later, but we are measuring a quotient: (divergence between landscape and Ansatz) / (reduced free energy of landscape). Here the denominator heuristically measures the (minus) log probability that a randomly selected weight has loss $<\epsilon$, whereas the divergence is the KL divergence from the Ansatz to the landscape, which is exactly the difference of reduced free energies between the Ansatz and the landscape. Samples of the landscape give a matching bound from the other side; see "Approximating a loss landscape".

[^3]: Checked for the true loss at one temperature, against a landscape computed with fresh data at every step from a pool of two million contexts; see "Precise statements" in the companion appendix.

[^4]: In high dimensions "independence" can be misleading, but I think it is reasonable to take this as evidence that the loss landscape seems to be somewhat decouplable into smaller components.

[^5]: In the wide neighborhood (3.2 times the main size, also scored in the table below), a search along the lowest-curvature directions at typical models finds crescent-shaped, ring-shaped and two-lobed slices in a few directions involving one or two neurons each; the header picture is one of them. That search was not run in the main neighborhood, where the slices I did examine (256 single-neuron rescaling planes and the planes drawn in this post) are close to Gaussian. See "Soft-direction planes" in the [companion appendix](https://github.com/mvaintrob/tinystories-loss-landscape/blob/main/post/appendix.md).

[^6]: In practice, the difference between hard and soft cutoff doesn't matter that much for quantities we most care about, and it is typically possible to efficiently convert samplers for one to samplers for the other.

[^7]: We check this in practice by empirically verifying stability of various measurements to increasing the data set size while keeping the parameter $\beta$ fixed. Note that compared to an SLT formalism, the parameter $\beta$ here scales the *average* loss, so corresponds to $\beta n$ in those contexts.

[^8]: Precisely: the output is first centered over its $d$ coordinates, which is all the final layer can see, and $c=2.81$. We also ran a variant of this loss, KL-quadratic, which weights the change of the logits by the softmax curvature of each input (the second-order expansion of the KL divergence from the trained prediction). It behaves like MSE in the main neighborhood and is not reported here.
