"""One-image-at-a-time generation and upload preprocessing for the API.

Reproducibility rule: image ``i`` of a request with seed ``s`` uses seed ``s + i``
and is computed ALONE (model batch of 1) from ``torch.Generator(s + i)``. So a
request with ``batch_size=1, seed=s+i`` recreates it byte for byte on the same
machine, torch build and thread count. Across machines only near-equality can be
expected. Seeds are limited to 32 bits because torch's CPU generator ignores the
higher bits (``s`` and ``s + 2**32`` give the same noise).
"""
from __future__ import annotations

import io
import warnings

import torch
from PIL import Image, ImageOps

MAX_SEED = 2**32 - 1
MAX_UPLOAD_BYTES = 1024 * 1024
MIN_UPLOAD_SIDE = 8
MAX_UPLOAD_SIDE = 1024


class UploadError(ValueError):
    """The message is safe to send to a client."""


def png_bytes(image01: torch.Tensor) -> bytes:
    """A ``[1,28,28]`` tensor in [0, 1] as an 8-bit grayscale PNG."""
    array = (image01.clamp(0, 1) * 255).round().to(torch.uint8).squeeze(0).cpu().numpy()
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@torch.inference_mode()
def vae_prior_latent(model, seed: int) -> list[float]:
    return torch.randn(1, model.latent_dim, generator=torch.Generator().manual_seed(seed))[0].tolist()


@torch.inference_mode()
def vae_decode_png(model, z: list[float]) -> bytes:
    return png_bytes(model.decode(torch.tensor([z], dtype=torch.float32))[0])


def ddpm_png(
    net, schedule, *, seed: int, steps: int, eta: float, clip_x0: bool, trajectory: list | None = None,
    frames: int = 0,
) -> tuple[bytes, dict]:
    """``(png, sampling metadata)`` for one image.

    With ``frames >= 2``, that many evenly spaced states of THIS run plus the
    final image are appended to ``trajectory`` as ``(timestep, x_t_png, x0_png)``.
    Recording does not change the noise or the result.
    """
    from api.mnist_ddpm import sample_images

    with torch.inference_mode():
        result = sample_images(
            net, schedule, 1, steps=steps, eta=eta, seed=seed, clip_x0=clip_x0, trajectory_points=frames
        )
    for state in result.trajectory:
        trajectory.append((
            state["timestep"],
            png_bytes((state["x_t"][0] + 1) / 2),
            png_bytes((state["x0_pred"][0] + 1) / 2),
        ))
    return png_bytes(result.images[0]), result.metadata


def preprocess_upload(data: bytes, invert: bool) -> torch.Tensor:
    """PNG/JPEG bytes -> ``[1,1,28,28]`` in [0, 1]. Nothing is written anywhere.

    Assumes MNIST's convention: a LIGHT digit on a DARK background. Nothing is
    guessed; ``invert=True`` is for dark-on-light input. Steps, in order:
    EXIF orientation; transparency composited onto the background colour (black,
    or white when inverting); ITU-R 601 grayscale; optional inversion; padding to
    a square with black (aspect ratio kept); bilinear resize to 28x28. There is no
    cropping or MNIST-style centre-of-mass alignment.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as source:
                width, height = source.size  # from the header, before decoding pixels
                if not (
                    MIN_UPLOAD_SIDE <= width <= MAX_UPLOAD_SIDE
                    and MIN_UPLOAD_SIDE <= height <= MAX_UPLOAD_SIDE
                ):
                    raise UploadError(
                        f"image sides must be {MIN_UPLOAD_SIDE} to {MAX_UPLOAD_SIDE} pixels"
                    )
                if getattr(source, "n_frames", 1) != 1:
                    raise UploadError("animated images are not accepted")
                source.load()
                image = ImageOps.exif_transpose(source)
                if image.mode.startswith("I"):  # 16-bit grayscale PNG
                    image = image.convert("I").point(lambda v: v / 256)
                elif image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white" if invert else "black")
                    image = Image.alpha_composite(background, rgba)
                gray = image.convert("L")
    except UploadError:
        raise
    except Exception:
        raise UploadError("the body is not a readable PNG or JPEG image") from None
    if invert:
        gray = ImageOps.invert(gray)
    side = max(gray.size)
    square = Image.new("L", (side, side), 0)
    square.paste(gray, ((side - gray.width) // 2, (side - gray.height) // 2))
    small = square.resize((28, 28), Image.BILINEAR)
    return torch.tensor(list(small.getdata()), dtype=torch.float32).view(1, 1, 28, 28) / 255.0


@torch.inference_mode()
def vae_reconstruction(model, x: torch.Tensor) -> tuple[bytes, float]:
    """Decode the posterior MEAN; returns ``(png, mse against the 28x28 input)``."""
    recon = model.reconstruct(x)
    return png_bytes(recon[0]), float(((recon - x) ** 2).mean())
