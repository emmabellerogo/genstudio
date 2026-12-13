# VAE and DDPM theory

> **AI-ASSISTED DRAFT.** Written with AI help for the student to check, work
> through and rewrite in their own words. It is not the student's independent
> work and should not be submitted as it stands.

## 1. VAE: the ELBO from the variational principle

Model: a latent z with prior p(z) = N(0, I) of dimension 20, and a decoder
p_θ(x|z). We would like to maximise the log-likelihood

```math
\log p_\theta(x) = \log \int p_\theta(x|z)\,p(z)\,dz ,
```

but the integral is intractable, and so is the posterior p_θ(z|x). Introduce an
approximate posterior q_φ(z|x). Since log p_θ(x) does not depend on z,

```math
\begin{aligned}
\log p_\theta(x)
&= \mathbb{E}_{q_\phi}\!\left[\log \frac{p_\theta(x,z)}{p_\theta(z|x)}\right] \\
&= \underbrace{\mathbb{E}_{q_\phi}\!\left[\log \frac{p_\theta(x,z)}{q_\phi(z|x)}\right]}_{\text{ELBO}(\theta,\phi;x)}
 + \underbrace{\mathrm{KL}\big(q_\phi(z|x)\,\|\,p_\theta(z|x)\big)}_{\ge 0} .
\end{aligned}
```

So the ELBO is a lower bound on log p_θ(x) (Jensen's inequality gives the same
bound). The variational principle is to replace an intractable inference problem
with an optimisation: for fixed θ, raising the ELBO over φ lowers the KL to the
true posterior by exactly the same amount; raising it over θ improves a lower
bound on the likelihood. Splitting p_θ(x,z) = p_θ(x|z) p(z) gives

```math
\text{ELBO} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big).
```

The first term rewards reconstruction. The second keeps the code close to the prior.

### This code's choices

- q_φ(z|x) = N(μ, diag(σ²)); the encoder outputs μ and `logvar` = log σ².
- The decoder outputs logits of per-pixel Bernoulli means y. The reconstruction
  term is binary cross-entropy summed over 784 pixels.
- Minimised per image (nats), with β = 1:

```math
-\text{ELBO} = \sum_{i=1}^{784}\mathrm{BCE}(y_i, x_i)
 \;-\; \tfrac12\sum_{j=1}^{20}\big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big).
```

**KL term.** For one dimension, KL(N(μ,σ²) ‖ N(0,1)) is
E_q[log q(z) − log p(z)] = E_q[−½ log σ² − (z−μ)²/(2σ²) + z²/2]. Using
E_q[(z−μ)²] = σ² and E_q[z²] = μ² + σ² gives ½(μ² + σ² − log σ² − 1).
Dimensions are independent, so they add.

**Grayscale caveat.** MNIST pixels lie in [0, 1], where BCE is not the log of a
normalised density. It equals the expected Bernoulli log-likelihood of a random
binarisation b ~ Bernoulli(x), so the objective bounds E_b[log p_θ(b)], not the
log-density of the grayscale image.

**Reparameterisation.** z = μ + σ·ε with ε ~ N(0, I) moves the randomness outside
the network, so gradients reach μ and σ. One sample of z per image is used.

### KL as a latent regulariser

Without the KL term the encoder could give every image a tiny, far-apart region
of latent space: excellent reconstruction, but prior samples would fall in gaps
the decoder never saw. The KL term penalises means far from 0 (μ²) and variances
collapsing to 0 (−log σ²). Posteriors therefore overlap and cover the region that
sampling draws from, which is what makes generation and interpolation work.

Averaged over the data, the KL splits into the information z carries about x plus
KL(q(z) ‖ p(z)), where q(z) is the average of all posteriors. It both limits
information capacity and pulls q(z) towards the prior. It does not guarantee that
q(z) equals p(z). Too strong a penalty can make dimensions ignore x (posterior
collapse).

Observed at the selected checkpoint (validation): reconstruction 78.29 nats + KL
20.51 nats = 98.79 nats.

## 2. DDPM forward process

Notation: t = 1..T with T = 1000. **The code is 0-indexed**, so its `t` is this
t minus 1. β rises linearly from 1e-4 to 0.02; α_t = 1 − β_t and
ᾱ_t = α_1 α_2 … α_t, with ᾱ_0 = 1. Data x_0 is scaled to [−1, 1].

The forward process is fixed and has no parameters:

```math
q(x_t|x_{t-1}) = \mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\; \beta_t I\big).
```

Unrolling two steps gives x_t = √(α_t α_{t−1}) x_{t−2} plus two independent
Gaussian noises with total variance α_t β_{t−1} + β_t = 1 − α_t α_{t−1}.
Repeating down to x_0 (induction):

```math
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\qquad \varepsilon\sim\mathcal N(0,I).
```

So any noise level can be sampled in one step. ᾱ_T is about 4e-5 here, so x_T is
very nearly pure noise.

## 3. DDPM reverse process

Generation needs q(x_{t−1}|x_t), which depends on the unknown data distribution.
Conditioned on x_0 it is tractable by Bayes' rule:

```math
q(x_{t-1}|x_t,x_0) \propto q(x_t|x_{t-1})\;q(x_{t-1}|x_0).
```

Both factors are Gaussian, so collect the terms in x_{t−1}:

- precision: α_t/β_t + 1/(1−ᾱ_{t−1}), giving variance
  β̃_t = β_t (1−ᾱ_{t−1}) / (1−ᾱ_t);
- mean: β̃_t ( √α_t x_t / β_t + √ᾱ_{t−1} x_0 / (1−ᾱ_{t−1}) ), that is

```math
\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0
 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t .
```

We model p_θ(x_{t−1}|x_t) = N(μ_θ(x_t,t), σ_t² I), starting from p(x_T) = N(0, I).

## 4. From the ELBO to the noise-prediction loss

The same variational argument, with x_1..x_T as latents and q fixed:

```math
\log p_\theta(x_0) \ge \mathbb{E}_q\!\left[\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}|x_0)}\right].
```

For t ≥ 2, rewrite each forward step with Bayes' rule:

```math
q(x_t|x_{t-1}) = q(x_{t-1}|x_t,x_0)\,\frac{q(x_t|x_0)}{q(x_{t-1}|x_0)} .
```

The ratios telescope, and the negative bound becomes

```math
\underbrace{\mathrm{KL}(q(x_T|x_0)\,\|\,p(x_T))}_{L_T}
+ \sum_{t=2}^{T}\underbrace{\mathbb E_q\,\mathrm{KL}\big(q(x_{t-1}|x_t,x_0)\,\|\,p_\theta(x_{t-1}|x_t)\big)}_{L_{t-1}}
\;\underbrace{-\;\mathbb E_q\log p_\theta(x_0|x_1)}_{L_0}.
```

L_T has no trainable parameters. With σ_t² = β̃_t, each L_{t−1} compares two
Gaussians of equal variance:

```math
L_{t-1} = \mathbb E\left[\frac{1}{2\sigma_t^2}\,\|\tilde\mu_t - \mu_\theta\|^2\right].
```

Now substitute x_0 = (x_t − √(1−ᾱ_t) ε)/√ᾱ_t into the posterior mean:

```math
\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon\right).
```

Only ε is unknown given x_t, so let a network ε_θ(x_t, t) predict it and give
μ_θ the same form. Then

```math
L_{t-1} = \mathbb E\left[\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}\,
\|\varepsilon - \varepsilon_\theta(x_t,t)\|^2\right].
```

Ho et al. (2020) drop the weight:

```math
L_{\text{simple}} = \mathbb E_{t,x_0,\varepsilon}\,\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon,\; t\big)\big\|^2 .
```

The code takes the **mean** over pixels (a factor 1/784), samples t uniformly over
all 1000 levels and averages over the batch. L_simple is therefore a
**reweighted** version of the bound, not the ELBO itself: relative to it, it gives
less emphasis to very low noise levels. The first step (t = 1) has β̃_1 = 0 and
is handled by the L_0 term in the paper, which uses a discretised decoder; this
project does not implement that decoder and reports no likelihood for the DDPM.

### Intuition

Take a digit, add a known amount of static, and ask the network which static was
added. To answer it must know what digits look like, because the noise is
whatever does not belong to a plausible digit. At low noise it learns fine stroke
detail; at high noise it learns overall shape. Sampling starts from pure static
and repeatedly removes a little of the predicted noise.

The best possible predictor is the average noise given x_t. Several digit and
noise pairs can produce the same x_t, so the loss cannot reach zero. It flattens
early, and samples have to be inspected as well.

The noise prediction also points towards cleaner images:
∇ log q(x_t|x_0) = −ε/√(1−ᾱ_t) (the score).

Selected checkpoint: validation MSE 0.02157 (EMA weights). Predicting zero would
score about 1.

## 5. Sampling as implemented

- **Ancestral DDPM** (`sampler: "ddpm"`): all 1000 steps. From x_t predict x̂_0,
  clip it to [−1, 1], then draw from q(x_{t−1}|x_t, x̂_0) with variance β̃_t. The
  last step adds no noise and returns x̂_0.
- **DDIM** (default: 50 steps, η = 0; Song et al. 2021): a different reverse
  process with the same marginals q(x_t|x_0), so the same trained network is
  reused. It visits a subsequence of timesteps; with η = 0 the only randomness is
  x_T. It is not the DDPM sampler, and results should be labelled DDIM.

When x̂_0 is clipped, ε is recomputed from it so that the update stays
consistent ([api/mnist_ddpm.py](../api/mnist_ddpm.py)).

## References to check

- Kingma and Welling, *Auto-Encoding Variational Bayes*, 2014.
- Ho, Jain and Abbeel, *Denoising Diffusion Probabilistic Models*, 2020.
- Song, Meng and Ermon, *Denoising Diffusion Implicit Models*, 2021.
