"""GenStudio UI -- Cloud #1 (Streamlit Community Cloud).

A thin client: models run in the FastAPI service; the only database access is a
READ-ONLY anon-key query for the Sample Audit tab. No torch, no service-role key,
no signing secret and no evaluator token belong here.

Secrets (see .streamlit/secrets.toml.example): API_URL, SUPABASE_URL,
SUPABASE_ANON_KEY and, optionally, PROVENANCE_PUBLIC_KEY.

No request is made until a button is pressed, so a sleeping API does not block
the page.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

UI_DIR = Path(__file__).resolve().parent
for entry in (str(UI_DIR), str(UI_DIR.parent)):
    if entry not in sys.path:
        sys.path.append(entry)

import api_client  # noqa: E402
import audit_store  # noqa: E402
import content  # noqa: E402
from animation import animation_html  # noqa: E402
from comparison import comparison_rows, timing_rows  # noqa: E402
from api_client import ApiFailure  # noqa: E402
from audit_store import AuditError  # noqa: E402
from manifest_check import FAILED, VERIFIED, check_manifest  # noqa: E402

PAGE_SIZE = 10
RECONSTRUCTION_FIGURE = UI_DIR / "assets" / "vae_reconstructions.png"


def secret(name: str) -> str:
    if not st.secrets.load_if_toml_exists():
        return ""
    return str(st.secrets.get(name, "")).strip()


def run_request(key: str, spinner: str, call) -> None:
    """Replace ``st.session_state[key]`` with the result or failure of one attempt."""
    st.session_state.pop(key, None)
    with st.spinner(spinner):
        try:
            st.session_state[key] = {"ok": call()}
        except ApiFailure as failure:
            st.session_state[key] = {"error": failure}


def show_failure(failure: ApiFailure) -> None:
    st.error(failure.message)
    if failure.code == "audit_logging_failed":
        d = failure.details
        st.warning(
            f"The batch is not atomic. Stored and staying stored: {d.get('committed_sample_ids') or 'none'}. "
            f"May or may not be stored: {d.get('unconfirmed_sample_id') or 'unknown'} "
            f"(failed at index {d.get('failed_index')}). Later images were not attempted. "
            "A new attempt creates new sample ids."
        )


def result_of(key: str):
    """The successful result under ``key`` (after showing any failure), else None."""
    state = st.session_state.get(key)
    if not state:
        return None
    if "error" in state:
        show_failure(state["error"])
        return None
    return state["ok"]


def markdown_table(rows: list) -> None:
    """Instead of st.dataframe: no pyarrow needed. Values must not come from free text."""
    names = list(rows[0])
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(str(row[n]).replace("|", "/") for n in names) + " |" for row in rows]
    st.markdown("\n".join(lines))


def show_images(samples: list, width: int = 84) -> None:
    st.image([s["png"] for s in samples], caption=[f"seed {s['seed']}" for s in samples], width=width)


def show_samples(result: dict, key: str, caption_key: str = "seed") -> None:
    samples = result["samples"]
    if caption_key == "seed":
        show_images(samples)
    else:
        st.image([s["png"] for s in samples], caption=[f"step {s['index'] + 1}" for s in samples], width=84)
    st.caption(
        f"{result['model_family'].upper()} run {result['run_id']} - signing key {result['key_id']} - "
        f"checkpoint {result['checkpoint_sha256'][:12]}..."
    )
    with st.expander("Sample ids, hashes, settings and downloads"):
        st.json(result["settings"])
        markdown_table([{k: s[k] for k in ("sample_id", "seed", "sha256")} for s in samples])
        ids = [s["sample_id"] for s in samples]
        chosen = st.selectbox("Sample to download", ids, key=f"{key}_download_id")
        sample = samples[ids.index(chosen)]
        st.download_button(
            "Download exact PNG", sample["png"], file_name=f"{chosen}.png", mime="image/png",
            key=f"{key}_download",
        )


def seed_input(label: str, key: str, value: int = 0) -> int:
    return int(st.number_input(label, min_value=0, max_value=api_client.MAX_SEED, value=value, step=1, key=key))


# ------------------------------------------------------------------------- VAE
def vae_tab(api_url: str) -> None:
    st.header("Sample from the VAE")
    st.subheader("Prior samples")
    st.caption("z ~ N(0, I) decoded. Image i uses seed + i. Every image is signed and logged.")
    c1, c2 = st.columns(2)
    with c1:
        seed = seed_input("Seed", "vae_seed")
    batch = c2.number_input("Batch size", 1, api_client.MAX_BATCH, 16, key="vae_batch")
    if st.button("Sample VAE", type="primary", key="vae_go"):
        payload = api_client.vae_prior_payload(seed, batch)
        run_request("vae", "Sampling (a sleeping server can take a minute)...",
                    lambda: api_client.sample_vae(api_url, payload))
        result = st.session_state["vae"].get("ok")
        if result:
            latents = st.session_state.setdefault("latents", {})
            latents.update({s["seed"]: s["z"] for s in result["samples"] if s.get("z")})
    result = result_of("vae")
    if result:
        show_samples(result, "vae")

    st.subheader("Latent interpolation")
    latents = st.session_state.get("latents", {})
    if len(latents) < 2:
        st.info("Generate at least two prior samples above. Their returned latents become the endpoints.")
        return
    seeds = sorted(latents)
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox("Start (seed of a sample above)", seeds, index=0, key="interp_start")
    end = c2.selectbox("End (seed of a sample above)", seeds, index=1, key="interp_end")
    steps = c3.slider("Images on the path", 2, 16, 8, key="interp_steps")
    st.caption(
        f"A straight line between the two {api_client.LATENT_DIM}-dimensional latents. Each image is "
        "also signed and logged, with its z."
    )
    if st.button("Interpolate", key="interp_go"):
        payload = api_client.vae_interpolation_payload(latents[start], latents[end], steps)
        run_request("interp", "Decoding the path...", lambda: api_client.sample_vae(api_url, payload))
    result = result_of("interp")
    if result:
        show_samples(result, "interp", caption_key="step")


# ------------------------------------------------------------------------ DDPM
def ddpm_tab(api_url: str) -> None:
    st.header("Sample from the DDPM")
    sampler = st.radio(
        "Sampler", ["ddim", "ddpm"], horizontal=True, key="ddpm_sampler",
        format_func=lambda s: "DDIM (reduced steps)" if s == "ddim" else "DDPM ancestral (all 1000 steps)",
    )
    ancestral = sampler == "ddpm"
    c1, c2, c3 = st.columns(3)
    steps = c1.slider(
        "DDIM steps", 1, api_client.TRAIN_STEPS, 50, step=1, key="ddpm_steps", disabled=ancestral,
    )
    eta = c2.slider("eta (0 = deterministic)", 0.0, 1.0, 0.0, 0.05, key="ddpm_eta", disabled=ancestral)
    with c3:
        seed = seed_input("Seed", "ddpm_seed")
    animate = st.checkbox("Record the denoising animation (one image)", key="ddpm_animate")
    c1, c2, c3 = st.columns(3)
    batch = c1.number_input("Batch size", 1, api_client.MAX_BATCH, 4, key="ddpm_batch", disabled=animate)
    weights = c2.selectbox("Weights", ["ema", "raw"], key="ddpm_weights")
    clip = c3.checkbox("Clip predicted x0 to [-1, 1]", value=True, key="ddpm_clip")
    frames = st.slider("Animation frames", 2, 20, 10, key="ddpm_frames") if animate else None
    if ancestral:
        st.caption("Ancestral DDPM always uses 1000 steps and eta = 1, so at most 4 images per request.")

    payload = api_client.ddpm_payload(
        sampler=sampler, steps=steps, eta=eta, seed=seed, batch_size=1 if animate else batch,
        clip_x0=clip, weights=weights, trajectory_frames=frames,
    )
    problem = api_client.ddpm_problem(payload)
    if problem:
        st.warning(problem)
    st.caption("On a small free-tier server, many steps can take several minutes.")
    if st.button("Sample DDPM", type="primary", key="ddpm_go", disabled=problem is not None):
        run_request("ddpm", "Denoising...", lambda: api_client.sample_ddpm(api_url, payload))
        if "ok" in st.session_state["ddpm"]:
            st.session_state["ddpm"]["ok"]["animated"] = animate
    result = result_of("ddpm")
    if not result:
        return
    show_samples(result, "ddpm")
    if not result.get("animated"):
        return
    st.subheader("Denoising animation")
    try:
        trajectory = api_client.check_trajectory(result["samples"][0])
    except ApiFailure as failure:
        st.warning(failure.message)
        return
    st.caption(
        "Frames from the same run that produced the signed image above; the last predicted image is "
        "that image. Intermediate frames are NOT signed or stored. x_t is clipped to the display range."
    )
    components.html(animation_html(trajectory), height=300)
    with st.expander("All frames"):
        labels = [str(f["timestep"]) for f in trajectory]
        for field, title in (("x_t_png", "Noisy state x_t"), ("x0_pred_png", "Predicted clean image")):
            st.markdown(f"**{title}**")
            st.image([api_client.decode_png(f[field]) for f in trajectory], caption=labels, width=64)


# -------------------------------------------------------------- reconstruction
def reconstruct_tab(api_url: str) -> None:
    st.header("Reconstruct an image with the VAE")
    st.markdown(
        "Upload a PNG or JPEG of a digit (at most 1 MiB, 8 to 1024 px per side). The model expects a "
        "**light digit on a dark background**. The server converts it to 28x28 grayscale (no cropping "
        "or centring) and decodes the posterior mean."
    )
    st.info(
        "Stored: only the SHA-256 of the file. Not stored: the image, the reconstruction and the MSE. "
        "The reconstruction is not signed and does not appear in Sample Audit."
    )
    upload = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="recon_file")
    invert = st.checkbox("Invert (my image is dark on light)", key="recon_invert")
    if upload is None:
        return
    data = upload.getvalue()
    try:
        api_client.upload_content_type(data)
    except ApiFailure as failure:
        st.error(failure.message)
        return
    token = (hashlib.sha256(data).hexdigest(), invert)
    if st.button("Reconstruct", type="primary", key="recon_go"):
        run_request("recon", "Reconstructing...", lambda: api_client.reconstruct(api_url, data, invert))
        st.session_state["recon"]["token"] = token
    fresh = st.session_state.get("recon", {}).get("token") == token
    result = result_of("recon") if fresh else None
    left, right = st.columns(2)
    left.image(data, caption="Your upload (before server preprocessing)", width=196)
    if not result:
        return
    right.image(result["png"], caption="Reconstruction (28x28)", width=196)
    st.metric("Mean squared error", f"{result['recon_mse']:.5f}")
    st.caption(
        "MSE is between the reconstruction and the preprocessed 28x28 input, pixels in [0, 1]. "
        f"Input SHA-256: {result['input_sha256']}"
    )


# ------------------------------------------------------------------ evaluation
def format_metric(name: str, metric: dict) -> str:
    if metric.get("status") != "evaluated" or metric.get("value") is None:
        return f"**{name}:** not evaluated"
    line = f"**{name}:** {metric['value']:.4f}"
    low, high = metric.get("ci_low"), metric.get("ci_high")
    if low is not None and high is not None:
        line += f" - 95% interval [{low:.4f}, {high:.4f}]"
        if metric.get("ci_method"):
            line += f" ({metric['ci_method']})"
    else:
        reason = metric.get("ci_unavailable_reason") or "none stored"
        line += f" - interval unavailable: {reason}"
    if metric.get("split_std") is not None:
        line += f". Spread across splits {metric['split_std']:.4f} (not a confidence interval)"
    return line


def show_run(run: dict) -> None:
    served = " (served)" if run.get("configured_for_serving") else " (not served)"
    st.markdown(f"#### {run['model_family'].upper()} run {run['run_id']}{served}")
    st.markdown(format_metric("FID", run.get("fid") or {}))
    st.markdown(format_metric("Inception Score", run.get("inception_score") or {}))
    source = run.get("evaluation")
    if source:
        st.markdown(
            f"Conditions: {source['n_generated']} generated vs {source['n_reference']} reference images; "
            f"{source['sampler'].get('label') or source['sampler'].get('sampler')}; "
            f"{'canonical' if source.get('canonical') else 'NON-canonical'}; recorded {source['recorded_at']}."
        )
        if source.get("reference_inception_score") is not None:
            st.caption(f"Inception Score of the real reference images: {source['reference_inception_score']:.4f}")
        with st.expander("Full protocol and environment"):
            st.json({k: source.get(k) for k in ("protocol", "environment", "protocol_id", "timing")})
    elif (run.get("fid") or {}).get("status") == "evaluated":
        st.warning("The conditions behind these values are not available.")
    with st.expander("Training record and history"):
        st.json({
            k: run.get(k) for k in (
                "created_at", "training_duration_seconds", "checkpoint_sha256", "training_metrics", "dataset",
            )
        })
        history = run.get("evaluation_history") or []
        if history:
            markdown_table([
                {
                    "recorded_at": h["recorded_at"], "canonical": h["canonical"], "fid": h["fid"],
                    "inception_score": h["inception_score"], "n_generated": h["n_generated"],
                    "n_reference": h["n_reference"], "sampler": h["sampler"].get("label"),
                }
                for h in history
            ])
        else:
            st.caption("No stored evaluation history.")


def show_metrics(body: dict) -> None:
    if not body.get("history_available"):
        st.warning("Evaluation history could not be read, so conditions and intervals may be missing.")
    runs = body["runs"]
    if not runs:
        st.info("No registered model runs, so nothing has been evaluated.")
    comparison = body["comparison"]
    if comparison.get("comparable"):
        st.success(f"The served VAE and DDPM values are comparable: {comparison.get('reason')}.")
    else:
        st.warning(f"Do not compare the two models' values: {comparison.get('reason')}.")
    served = [r for r in runs if r.get("configured_for_serving")]
    if served:
        st.subheader("Stored model comparison")
        markdown_table(comparison_rows(served))
        st.caption("Values read from runs through /metrics. Intervals use the methods detailed below; IS is not digit accuracy.")
        timings = timing_rows(served)
        if timings:
            st.subheader("Local sampling-speed measurements")
            markdown_table(timings)
            st.caption(
                "Local generation plus PNG encoding after warm-up; excludes model loading, signing, "
                "database and HTTP. These are not Render or browser latency measurements. "
                "Compare speed only with matching device, mode, image count and sampler settings."
            )
        for column, run in zip(st.columns(len(served)), served):
            with column:
                show_run(run)
    others = [r for r in runs if not r.get("configured_for_serving")]
    if others:
        with st.expander(f"Other registered runs ({len(others)})"):
            for run in others:
                st.divider()
                st.markdown(f"**{run['model_family'].upper()} run {run['run_id']}**")
                st.markdown(format_metric("FID", run.get("fid") or {}))
                st.markdown(format_metric("Inception Score", run.get("inception_score") or {}))
    st.subheader("Limitations of these metrics")
    for item in body.get("limitations") or []:
        st.markdown(f"- {item}")
    st.subheader("Dataset card")
    for name, value in (body.get("dataset_card") or {}).items():
        st.markdown(f"- **{name.replace('_', ' ')}:** {value}")


def evaluation_tab(api_url: str) -> None:
    st.header("Evaluation: VAE vs DDPM")
    st.subheader("Side-by-side sample gallery")
    st.caption(
        "New samples from both served models with the same seed: VAE prior draws, and DDPM with 50-step "
        "DDIM (eta 0, EMA weights). Each press creates signed, logged records. This qualitative gallery "
        "is not the image set behind FID / IS."
    )
    c1, c2 = st.columns(2)
    with c1:
        seed = seed_input("Seed", "gallery_seed")
    count = c2.number_input("Images per model", 1, api_client.MAX_BATCH, 32, key="gallery_count")
    if st.button("Generate comparison gallery", type="primary", key="gallery_go"):
        vae = api_client.vae_prior_payload(seed, count)
        ddpm = api_client.ddpm_payload(
            sampler="ddim", steps=50, eta=0.0, seed=seed, batch_size=count, clip_x0=True, weights="ema"
        )
        run_request("gallery_vae", "VAE...", lambda: api_client.sample_vae(api_url, vae))
        run_request("gallery_ddpm", "DDPM (50-step DDIM)...", lambda: api_client.sample_ddpm(api_url, ddpm))
    for column, family in zip(st.columns(2), ("vae", "ddpm")):
        with column:
            st.markdown(f"**{family.upper()}**")
            result = result_of(f"gallery_{family}")
            if result:
                show_images(result["samples"], width=56)
                st.caption(f"Run {result['run_id']}, {len(result['samples'])} images.")
            elif f"gallery_{family}" not in st.session_state:
                st.caption("Not generated in this session.")

    if RECONSTRUCTION_FIGURE.is_file():
        with st.expander("VAE reconstructions of 32 MNIST test images (saved training figure)"):
            st.image(str(RECONSTRUCTION_FIGURE))
            st.caption(
                "Static figure from the local full training run (best epoch 90): originals in odd rows, "
                "posterior-mean reconstructions in even rows. It is not generated live, not signed or "
                "logged, and not checked against the checkpoint the API serves."
            )

    st.subheader("FID and Inception Score (stored values)")
    if st.button("Load metrics", key="metrics_go"):
        run_request("metrics", "Loading stored metrics...", lambda: api_client.metrics(api_url))
    body = result_of("metrics")
    if body:
        show_metrics(body)
    elif "metrics" not in st.session_state:
        st.caption("Press 'Load metrics' to read what has been stored. Nothing is computed by this app.")


# ---------------------------------------------------------------- sample audit
def _load_page(url: str, key: str, offset: int) -> None:
    try:
        rows, total = audit_store.list_samples(audit_store.make_client(url, key), PAGE_SIZE, offset)
        st.session_state["audit_page"] = {"rows": rows, "total": total, "offset": offset}
    except AuditError as exc:
        st.session_state["audit_page"] = {"error": str(exc)}


def _open_sample(url: str, key: str, sample_id: str) -> None:
    try:
        sample_id = audit_store.parse_sample_id(sample_id)
        found = audit_store.get_sample(audit_store.make_client(url, key), sample_id)
        state = {"ok": found} if found else {"error": f"No sample has the id {sample_id}."}
    except AuditError as exc:
        state = {"error": str(exc)}
    st.session_state["audit_detail"] = state


def show_detail(audit: dict, public_key_pem: str) -> None:
    sample, manifest, run = audit["sample"], audit["manifest"], audit["run"]
    st.markdown(f"#### Sample `{sample['id']}`")
    status, explanation = check_manifest(audit, public_key_pem)
    {VERIFIED: st.success, FAILED: st.error}.get(status, st.warning)(explanation)
    left, right = st.columns([1, 4])
    thumbnail = audit_store.thumbnail_bytes(sample.get("thumbnail_b64"))
    if thumbnail:
        left.image(thumbnail, caption="stored preview", width=112)
    else:
        left.warning("Preview unreadable")
    right.json({
        "created_at": sample.get("created_at"), "run_id": sample.get("run_id"),
        "model_family": (run or {}).get("model_family"), "seed": sample.get("generation_seed"),
        "image_sha256": sample.get("sample_hash"),
        "generation_settings": sample.get("denoising_steps_or_latent_summary"),
    })
    if not manifest:
        return
    st.markdown("**Signed manifest** (as stored)")
    st.json(manifest["signed_manifest_json"])
    st.download_button(
        "Download manifest JSON", json.dumps(manifest["signed_manifest_json"], indent=2),
        file_name=f"{sample['id']}.manifest.json", mime="application/json", key="audit_download",
    )
    png = st.file_uploader("Compare a downloaded PNG with this record's hash", type=["png"], key="audit_png")
    if png is not None:
        source = "signed manifest" if status == VERIFIED else "stored row (signature not verified)"
        if hashlib.sha256(png.getvalue()).hexdigest() == sample.get("sample_hash"):
            st.info(f"The file's SHA-256 matches the {source}.")
        else:
            st.error(f"The file's SHA-256 does NOT match the {source}.")


def audit_tab(url: str, key: str, public_key_pem: str) -> None:
    st.header("Sample Audit")
    st.caption("Read directly from Supabase with the public anon key (read-only). Newest samples first.")
    st.subheader("Look up a sample")
    wanted = st.text_input("Sample id", key="audit_lookup")
    if st.button("Look up", key="audit_lookup_go"):
        _open_sample(url, key, wanted)

    st.subheader("All past samples")
    page = st.session_state.get("audit_page") or {}
    offset, total = page.get("offset", 0), page.get("total", 0)
    c1, c2, c3 = st.columns(3)
    c1.button("Load / refresh newest", key="audit_load", on_click=_load_page, args=(url, key, 0))
    c2.button(
        "Newer", key="audit_prev", disabled=offset == 0,
        on_click=_load_page, args=(url, key, max(offset - PAGE_SIZE, 0)),
    )
    c3.button(
        "Older", key="audit_next", disabled=offset + PAGE_SIZE >= total,
        on_click=_load_page, args=(url, key, offset + PAGE_SIZE),
    )
    if "error" in page:
        st.error(page["error"])
    elif page:
        rows = page["rows"]
        if not rows:
            st.info("No samples have been logged.")
        else:
            st.caption(f"{offset + 1} to {offset + len(rows)} of {total}")
        for row in rows:
            cols = st.columns([1, 5, 1])
            thumbnail = audit_store.thumbnail_bytes(row.get("thumbnail_b64"))
            if thumbnail:
                cols[0].image(thumbnail, width=56)
            else:
                cols[0].caption("no preview")
            settings = row.get("denoising_steps_or_latent_summary") or {}
            kind = settings.get("kind", "?") if isinstance(settings, dict) else "?"
            cols[1].markdown(
                f"`{row['id']}`  \n{str(kind).upper()} - run {row['run_id']} - seed "
                f"{row['generation_seed']} - {row['created_at']}"
            )
            cols[2].button("Open", key=f"open_{row['id']}", on_click=_open_sample, args=(url, key, row["id"]))
    else:
        st.caption("Press 'Load / refresh newest' to list samples.")

    detail = st.session_state.get("audit_detail")
    if detail:
        st.divider()
        if "error" in detail:
            st.error(detail["error"])
        else:
            show_detail(detail["ok"], public_key_pem)


# ------------------------------------------------------------------------ page
def sidebar(api_url: str) -> None:
    with st.sidebar:
        st.subheader("Service status")
        if not api_url:
            st.error("API_URL is not configured.")
        st.caption("A free-tier server sleeps when idle; the first request can take about a minute.")
        if st.button("Check / wake API", key="wake"):
            run_request("health", "Waking the API...", lambda: api_client.health(api_url))
            if "ok" in st.session_state["health"]:
                run_request("ready", "Checking models, database and signing...",
                            lambda: api_client.readiness(api_url))
            else:
                st.session_state.pop("ready", None)
        health = result_of("health")
        if health:
            st.write(f"Liveness: {health.get('status', 'unknown')}")
        ready = result_of("ready")
        if ready:
            (st.success if ready["ready"] else st.warning)("Ready" if ready["ready"] else "Not ready")
            for name, state in ready["components"].items():
                st.write(f"{name}: {state}")


def main() -> None:
    st.set_page_config(page_title="GenStudio", layout="wide")
    st.markdown(
        '<style>[data-testid="stImage"] img {image-rendering: pixelated;}</style>', unsafe_allow_html=True
    )
    st.title("GenStudio: generative sampling with provenance")
    st.caption("Streamlit (this page) - FastAPI (VAE and DDPM) - Supabase (audit records)")
    api_url = secret("API_URL")
    sidebar(api_url)
    tabs = st.tabs([
        "Concepts", "Sample from VAE", "Sample from DDPM", "Reconstruct", "Evaluation", "Sample Audit",
        "Provenance & Model Card",
    ])
    with tabs[0]:
        content.concepts()
    with tabs[1]:
        vae_tab(api_url)
    with tabs[2]:
        ddpm_tab(api_url)
    with tabs[3]:
        reconstruct_tab(api_url)
    with tabs[4]:
        evaluation_tab(api_url)
    with tabs[5]:
        audit_tab(secret("SUPABASE_URL"), secret("SUPABASE_ANON_KEY"), secret("PROVENANCE_PUBLIC_KEY"))
    with tabs[6]:
        content.provenance()


main()
