"""Static explanations for the Concepts and Provenance tabs.

Matches api/mnist_vae.py, api/mnist_ddpm.py, api/provenance.py and api/genstudio.py.
No measured results are written here.
"""
from __future__ import annotations

import streamlit as st


def concepts() -> None:
    st.header("Variational autoencoder: deriving the ELBO")
    st.markdown(
        r"A latent-variable model draws $z \sim p(z)=\mathcal N(0,I)$ and then "
        r"$x \sim p_\theta(x\mid z)$. Training would ideally maximise the log evidence, but the "
        r"integral over $z$ is intractable:"
    )
    st.latex(r"\log p_\theta(x)=\log\int p_\theta(x\mid z)\,p(z)\,dz")
    st.markdown(
        r"**Variational principle.** Introduce any distribution $q_\phi(z\mid x)$ (the encoder), "
        r"multiply and divide by it, and apply Jensen's inequality ($\log$ is concave):"
    )
    st.latex(
        r"\log p_\theta(x)=\log \mathbb E_{q_\phi(z\mid x)}\!\left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]"
        r"\;\ge\;\mathbb E_{q_\phi(z\mid x)}\!\left[\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]"
        r"=:\mathrm{ELBO}"
    )
    st.markdown(
        r"**The gap is exactly a KL divergence.** Since $p_\theta(x)=p_\theta(x,z)/p_\theta(z\mid x)$ "
        r"and $\log p_\theta(x)$ does not depend on $z$:"
    )
    st.latex(
        r"\log p_\theta(x)=\mathbb E_q\!\left[\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]"
        r"+\mathbb E_q\!\left[\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}\right]"
        r"=\mathrm{ELBO}+\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)"
    )
    st.markdown(
        r"KL is non-negative, so the ELBO is a lower bound, tight when $q_\phi$ equals the true "
        r"posterior. Raising it both fits the data and tightens the approximation. Splitting "
        r"$p_\theta(x,z)=p_\theta(x\mid z)\,p(z)$ gives the two terms we train:"
    )
    st.latex(
        r"\mathrm{ELBO}=\underbrace{\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction}}"
        r"-\underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{latent regulariser}}"
    )
    st.markdown(
        r"**Why the KL term matters.** It keeps each image's posterior close to the prior, so that "
        r"latents drawn from $\mathcal N(0,I)$ at sampling time fall where the decoder was trained, "
        r"and nearby latents decode to related images (which makes interpolation meaningful). "
        r"Without it the encoder could shrink each posterior to a point and behave like a plain "
        r"autoencoder with unused gaps. If it dominates, the posterior collapses to the prior and "
        r"$z$ carries no information."
    )
    st.markdown(r"With a diagonal Gaussian encoder the KL has a closed form:")
    st.latex(r"\mathrm{KL}=-\tfrac12\sum_{j=1}^{20}\big(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\big)")
    st.markdown(
        r"and the **reparameterisation trick** $z=\mu+\sigma\odot\varepsilon$, "
        r"$\varepsilon\sim\mathcal N(0,I)$, lets gradients reach $\mu$ and $\sigma$."
    )
    st.markdown(
        r"**In this project:** latent dimension 20, $\beta=1$, loss = binary cross-entropy summed "
        r"over 784 pixels + KL (negative ELBO, nats per image). MNIST pixels are grayscale, not "
        r"binary, so BCE omits the continuous-Bernoulli normaliser: the values are comparable "
        r"within this project only. Reconstruction decodes the posterior mean $\mu$."
    )

    st.header("Diffusion model (DDPM)")
    st.subheader("Forward (noising) process")
    st.markdown(
        r"Images are scaled to $[-1,1]$. A fixed Markov chain adds a little Gaussian noise at each "
        r"of $T=1000$ steps (linear $\beta_t$ from $10^{-4}$ to $0.02$):"
    )
    st.latex(r"q(x_t\mid x_{t-1})=\mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\,\beta_t I\big),"
             r"\qquad \alpha_t=1-\beta_t,\qquad \bar\alpha_t=\prod_{s\le t}\alpha_s")
    st.markdown(
        r"Composing two steps, the independent noises add in variance: "
        r"$\alpha_t(1-\alpha_{t-1})+(1-\alpha_t)=1-\alpha_t\alpha_{t-1}$. By induction any $x_t$ "
        r"can be sampled in one jump, and $x_T$ is close to pure noise:"
    )
    st.latex(r"x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,"
             r"\qquad\varepsilon\sim\mathcal N(0,I)")
    st.subheader("Reverse (denoising) process")
    st.markdown(r"The model starts from noise and learns each backward step as a Gaussian:")
    st.latex(r"p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t),\qquad"
             r"p_\theta(x_{t-1}\mid x_t)=\mathcal N\big(\mu_\theta(x_t,t),\,\sigma_t^2 I\big)")
    st.markdown(
        r"The same variational bound as above applies, with $x_{1:T}$ as the latents and $q$ fixed:"
    )
    st.latex(r"-\log p_\theta(x_0)\le\mathbb E_q\!\left[-\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]")
    st.markdown(
        r"For $t>1$, Bayes' rule gives $q(x_t\mid x_{t-1})=q(x_{t-1}\mid x_t,x_0)\,"
        r"q(x_t\mid x_0)/q(x_{t-1}\mid x_0)$. Substituting it, the marginal ratios telescope:"
    )
    st.latex(
        r"\mathbb E_q\Big[\underbrace{\mathrm{KL}\big(q(x_T\mid x_0)\|p(x_T)\big)}_{\text{no parameters}}"
        r"+\sum_{t=2}^{T}\underbrace{\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)}"
        r"_{\text{match each reverse step}}-\log p_\theta(x_0\mid x_1)\Big]"
    )
    st.markdown(r"The target posterior is Gaussian and known in closed form:")
    st.latex(
        r"q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_t I),\quad"
        r"\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\quad"
        r"\tilde\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}x_0"
        r"+\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t"
    )
    st.subheader("From the bound to the noise-prediction loss")
    st.markdown(r"Substitute $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon)/\sqrt{\bar\alpha_t}$:")
    st.latex(r"\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon\Big)")
    st.markdown(
        r"The only unknown is $\varepsilon$, so write $\mu_\theta$ in the same form with a network "
        r"$\varepsilon_\theta(x_t,t)$. The KL between Gaussians of equal variance is a scaled squared "
        r"distance between means:"
    )
    st.latex(
        r"L_{t-1}=\frac{\|\tilde\mu_t-\mu_\theta\|^2}{2\sigma_t^2}+C"
        r"=\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}"
        r"\,\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2+C"
    )
    st.markdown(r"Ho et al. (2020) drop the weighting factor, giving the **simple loss**:")
    st.latex(
        r"L_{\text{simple}}=\mathbb E_{t,x_0,\varepsilon}\,\big\|\varepsilon-\varepsilon_\theta\big("
        r"\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\;t\big)\big\|^2"
    )
    st.markdown(
        r"**Intuition:** mix a real digit with a known amount of known noise and ask the network "
        r"which noise was added. Knowing the noise is equivalent to knowing the clean image. "
        r"$L_{\text{simple}}$ is therefore a *reweighted* bound, not the bound itself: it "
        r"down-weights the very-low-noise steps relative to the bound, so training concentrates on "
        r"harder denoising. It also stands in for the $t=1$ decoder term. The code averages the "
        r"squared error over pixels and draws $t$ uniformly (indices $0..T-1$)."
    )
    st.subheader("Sampling: DDPM and DDIM")
    st.markdown(
        r"Both use the same trained $\varepsilon_\theta$ and first estimate "
        r"$\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon_\theta)/\sqrt{\bar\alpha_t}$ (optionally "
        r"clipped to $[-1,1]$). Moving from $t$ to an earlier visited step $s$:"
    )
    st.latex(
        r"x_s=\sqrt{\bar\alpha_s}\,\hat x_0+\sqrt{1-\bar\alpha_s-\sigma^2}\,\hat\varepsilon+\sigma\,\xi,"
        r"\qquad\sigma=\eta\sqrt{\tfrac{1-\bar\alpha_s}{1-\bar\alpha_t}}\sqrt{1-\tfrac{\bar\alpha_t}{\bar\alpha_s}}"
    )
    st.markdown(
        r"**DDPM (ancestral):** every one of the 1000 steps with $\eta=1$, which is the posterior "
        r"above with variance $\tilde\beta_t$. **DDIM:** a subsequence of steps (default 50), "
        r"deterministic when $\eta=0$. **50-step DDIM is not ancestral DDPM** with fewer steps: it "
        r"is a different, non-Markovian sampler for the same trained network, and its quality has "
        r"to be measured rather than assumed."
    )


def provenance() -> None:
    st.header("What the provenance manifest proves")
    st.markdown(
        "Each generated sample gets a **custom, C2PA-style** manifest signed with Ed25519. It is "
        "**not** a C2PA implementation: nothing is embedded in the PNG, there is no certificate "
        "chain or trusted timestamp, and C2PA tools cannot read it.\n\n"
        "Signed fields: sample id, run id, model family, checkpoint SHA-256, dataset, seed, full "
        "generation settings, creation time, SHA-256 of the exact PNG bytes, thumbnail hash, key id "
        "and algorithm.\n\n"
        "| A successful check shows | It does **not** show |\n"
        "|---|---|\n"
        "| The holder of the private key for your trusted public key signed this payload | That the "
        "claims are true; a compromised server or leaked key can sign anything |\n"
        "| The payload is unchanged since signing | That the named checkpoint really produced the "
        "image; nothing re-runs the model |\n"
        "| With the PNG, these are the exact bytes described | Anything about a screenshot, crop or "
        "re-encode; a mismatch does not mean an image is not AI-generated |\n"
        "| Stored columns and thumbnail agree with the payload | When it was really signed (the time "
        "is the server's own clock) |\n"
        "| | That no records were deleted, who requested the image, or that an unsigned image is real |\n\n"
        "A verifier must get the public key from somewhere other than the server or database that "
        "holds the manifests: anyone can sign false claims with their own key."
    )
    st.header("Data persisted / not persisted")
    left, right = st.columns(2)
    left.markdown(
        "**Persisted**\n\n"
        "- per sample: id, run id, image SHA-256, seed, generation settings (including a supplied "
        "latent `z`), time, a preview of at most 14x14 pixels, and the signed manifest\n"
        "- per uploaded reconstruction: only the SHA-256 of the file (plus row id and time), not "
        "publicly readable\n"
        "- per model run: configuration, training metrics, FID/IS once evaluated\n\n"
        "The sample and manifest tables are **publicly readable**."
    )
    right.markdown(
        "**Not persisted**\n\n"
        "- full-resolution generated PNGs\n"
        "- uploaded images and their reconstructions\n"
        "- denoising-animation frames (neither stored nor signed)\n"
        "- private signing keys (never in the database)\n\n"
        "This app keeps results and the uploaded file in the Streamlit session's memory while the "
        "page is open. A 14x14 preview of a digit is often recognisable; it is not anonymisation."
    )
    st.header("Model card (summary)")
    st.markdown(
        "- **VAE:** MLP 784-512-256 to a 20-dimensional latent, mirrored decoder; trained with the "
        "ELBO above.\n"
        "- **DDPM:** small noise-prediction U-Net (28, 14, 7 resolutions; one attention layer), "
        "T = 1000 linear schedule; EMA weights are used for sampling by default.\n"
        "- **Intended use:** a teaching demonstration of generative sampling and provenance. Not a "
        "general image generator and not a handwriting recogniser.\n"
        "- **Ethics:** generated digits could be passed off as real handwriting (for example on a "
        "forged form). A signed manifest and stored hash help show what this service produced, but "
        "are lost by a screenshot or re-encode and do not stop misuse."
    )
    st.header("Dataset card (summary)")
    st.markdown(
        "- **MNIST:** 70,000 grayscale 28x28 handwritten digits, distributed via torchvision.\n"
        "- **Splits:** 55,000 train and 5,000 validation (seed 42) from the official 60,000; the "
        "10,000 official test images are kept for evaluation.\n"
        "- **Licence:** commonly distributed as CC BY-SA 3.0; confirm with the source before "
        "redistribution.\n"
        "- **Limits:** centred, size-normalised digits; not representative of general handwriting "
        "or natural images."
    )
