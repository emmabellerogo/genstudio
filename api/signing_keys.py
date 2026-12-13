"""Signing-key generation and loading.

Generate a local key pair (run by hand, once; refuses to overwrite)::

    .venv/bin/python -m api.signing_keys generate

Writes ``keys/provenance_ed25519_private.pem`` (mode 0600, git-ignored) and the
matching ``..._public.pem``. Only paths and the public key id are printed.

Loading reads exactly one of these environment variables, and never creates a key:

* ``PROVENANCE_PRIVATE_KEY``      -- the PEM text itself (e.g. a Render secret)
* ``PROVENANCE_PRIVATE_KEY_FILE`` -- path to the PEM file (relative = repo root)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Mapping, Optional, Tuple

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from api.provenance import ProvenanceError, Signer, key_id_for

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEY_DIR = REPO_ROOT / "keys"
PRIVATE_NAME = "provenance_ed25519_private.pem"
PUBLIC_NAME = "provenance_ed25519_public.pem"
PRIVATE_KEY_ENV = "PROVENANCE_PRIVATE_KEY"
PRIVATE_KEY_FILE_ENV = "PROVENANCE_PRIVATE_KEY_FILE"


class SigningConfigError(ProvenanceError):
    """Signing or verification keys are missing or unusable."""


def _write_new(path: Path, data: bytes, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)  # never overwrites
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def generate_keypair(out_dir: Path = DEFAULT_KEY_DIR) -> Tuple[Path, Path, str]:
    """Create a new key pair; returns ``(private_path, public_path, key_id)``."""
    out_dir = Path(out_dir)
    private_path, public_path = out_dir / PRIVATE_NAME, out_dir / PUBLIC_NAME
    existing = [p for p in (private_path, public_path) if os.path.lexists(p)]
    if existing:
        raise SigningConfigError(
            f"refusing to overwrite {', '.join(map(str, existing))}; move the old key aside first"
        )
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    _write_new(
        private_path,
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        0o600,
    )
    _write_new(
        public_path,
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ),
        0o644,
    )
    return private_path, public_path, key_id_for(key.public_key())


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def load_signer(environ: Optional[Mapping[str, str]] = None) -> Signer:
    """Build a :class:`Signer` from the environment, or raise ``SigningConfigError``."""
    env = os.environ if environ is None else environ
    inline, path = env.get(PRIVATE_KEY_ENV, ""), env.get(PRIVATE_KEY_FILE_ENV, "")
    if bool(inline) == bool(path):
        problem = "both are set" if inline else "neither is set"
        raise SigningConfigError(
            f"set exactly one of {PRIVATE_KEY_ENV} or {PRIVATE_KEY_FILE_ENV} ({problem})"
        )
    if path:
        try:
            pem = _resolve(path).read_bytes()
        except OSError:
            raise SigningConfigError(f"cannot read the file named by {PRIVATE_KEY_FILE_ENV}") from None
    else:
        pem = inline.encode("utf-8")
    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except (ValueError, TypeError):
        key = None  # raised below, outside the handler, so no parser context is chained
    if not isinstance(key, Ed25519PrivateKey):
        raise SigningConfigError("the configured key is not an unencrypted Ed25519 PEM private key")
    return Signer(key)


def load_public_key(path: Path | str) -> Ed25519PublicKey:
    """A public key the CALLER trusts, e.g. the committed or separately shared PEM."""
    try:
        key = serialization.load_pem_public_key(_resolve(str(path)).read_bytes())
    except (OSError, ValueError, TypeError):
        raise SigningConfigError("cannot load an Ed25519 public key from that path") from None
    if not isinstance(key, Ed25519PublicKey):
        raise SigningConfigError("that is not an Ed25519 public key")
    return key


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["generate"])
    parser.parse_args(argv)
    try:
        private_path, public_path, key_id = generate_keypair(DEFAULT_KEY_DIR)
    except (SigningConfigError, FileExistsError) as exc:
        raise SystemExit(str(exc))
    print(f"private key: {private_path} (keep secret; git-ignored)")
    print(f"public key:  {public_path}")
    print(f"key_id:      {key_id}")


if __name__ == "__main__":
    main()
