# src/models/tokenizer_loader.py
"""
Robust loader for the MoE-LLaVA-StableLM-1.6B-4e tokenizer.

Why this exists:
  The tokenizer_config.json of LanguageBind/MoE-LLaVA-StableLM-1.6B-4e has
    "auto_map": {"AutoTokenizer": [
        "stabilityai/stablelm-2-1_6b--tokenization_arcade100k.Arcade100kTokenizer",
        null]}
  which points AutoTokenizer at the stabilityai repo. That repo has since
  removed `tokenization_arcade100k.py`, so AutoTokenizer.from_pretrained(...)
  fails with EntryNotFoundError (404) regardless of trust_remote_code.

  The fix: MoE-LLaVA vendors `Arcade100kTokenizer` locally at
    vendor/MoE-LLaVA/moellava/model/language_model/stablelm/tokenization_arcade100k.py
  and the snapshot dir DOES contain the `arcade100k.tiktoken` vocab file.
  We instantiate the vendored class directly, bypassing AutoTokenizer.

Offsets:
  Arcade100kTokenizer is a slow HF tokenizer (no return_offsets_mapping).
  Our probe pipeline needs (char_start, char_end) per subword to map gate
  rows back to word labels. We implement that manually using tiktoken's
  lossless `decode_tokens_bytes`, which is what Arcade100k uses under the
  hood. This yields byte-offsets that we convert to char-offsets via a
  pre-computed UTF-8 byte -> char index map.

Public API:
  load_moe_llava_tokenizer(model_path: str) -> OffsetTokenizerShim
    Accepts either an HF id (resolved to its cached snapshot) or a local
    snapshot dir containing `arcade100k.tiktoken`. Returns a shim exposing
      tok(text, add_special_tokens=False, return_offsets_mapping=True)
      -> {"input_ids": [...], "offset_mapping": [(s,e), ...]}
"""
from __future__ import annotations

import os
import sys
import unicodedata
from pathlib import Path
from typing import Any


_VENDOR_SUBPATH = "vendor/MoE-LLaVA"


def _ensure_vendor_on_path(project_root: Path) -> None:
    vp = str((project_root / _VENDOR_SUBPATH).resolve())
    if vp not in sys.path:
        sys.path.insert(0, vp)


def _find_project_root() -> Path:
    # This file: <root>/src/models/tokenizer_loader.py
    return Path(__file__).resolve().parent.parent.parent


def _resolve_snapshot_dir(model_path: str) -> Path:
    """Return a local dir that contains arcade100k.tiktoken + tokenizer_config.json.

    - If `model_path` is already such a dir, return it.
    - Otherwise treat it as an HF id and search the standard cache.
    """
    p = Path(model_path)
    if p.is_dir() and (p / "arcade100k.tiktoken").exists():
        return p

    # Look up cached snapshot under $HF_HOME/hub/models--<owner>--<name>/snapshots/*/
    candidates: list[Path] = []
    hf_home = os.environ.get("HF_HOME")
    roots: list[Path] = []
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    if "/" in model_path:
        owner, name = model_path.split("/", 1)
        repo_dir_name = f"models--{owner}--{name}"
        for root in roots:
            repo = root / repo_dir_name / "snapshots"
            if repo.is_dir():
                for snap in repo.iterdir():
                    if snap.is_dir() and (snap / "arcade100k.tiktoken").exists():
                        candidates.append(snap)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find a cached snapshot with arcade100k.tiktoken for "
            f"'{model_path}'. Searched HF_HOME and ~/.cache/huggingface/hub. "
            f"Pass a direct path to the snapshot dir instead."
        )
    # Prefer the most recently modified snapshot.
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


class OffsetTokenizerShim:
    """Thin wrapper giving Arcade100kTokenizer an HF-fast-like __call__."""

    def __init__(self, arcade_tokenizer: Any):
        self._tok = arcade_tokenizer
        # tiktoken.Encoding with decode_tokens_bytes()
        self._tk = arcade_tokenizer.tokenizer

    # Expose common HF tokenizer attrs for downstream code.
    @property
    def pad_token(self):
        return getattr(self._tok, "pad_token", None)

    @property
    def eos_token(self):
        return getattr(self._tok, "eos_token", None)

    @property
    def vocab_size(self):
        return self._tok.vocab_size

    def __getattr__(self, name):
        # Fallthrough so e.g. .encode / .decode work transparently.
        return getattr(self._tok, name)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        **_: Any,
    ) -> dict:
        # Arcade100kTokenizer.tokenize() normalizes with NFC internally; match that.
        norm = unicodedata.normalize("NFC", text)

        if add_special_tokens:
            # We don't need BOS/EOS for probe alignment, but support the flag.
            ids = self._tk.encode(norm, allowed_special="all", disallowed_special=())
        else:
            ids = self._tk.encode(norm, allowed_special=set(), disallowed_special=())

        out: dict = {"input_ids": list(ids)}
        if return_offsets_mapping:
            out["offset_mapping"] = self._compute_offsets(norm, ids)
        return out

    def _compute_offsets(self, norm_text: str, ids: list[int]) -> list[tuple[int, int]]:
        """Return (char_start, char_end) in `norm_text` for each token id.

        Strategy: tiktoken's decode_tokens_bytes gives exact UTF-8 bytes per
        token. Those bytes, concatenated, equal norm_text.encode('utf-8').
        We walk the byte stream and convert byte indices to char indices via
        a precomputed mapping.
        """
        text_bytes = norm_text.encode("utf-8")
        # byte_to_char[i] = char index whose UTF-8 representation starts at byte i
        # (or the char index to the left if i is mid-char)
        byte_to_char_start = [0] * (len(text_bytes) + 1)
        bi = 0
        for ci, ch in enumerate(norm_text):
            n = len(ch.encode("utf-8"))
            for k in range(n):
                byte_to_char_start[bi + k] = ci
            bi += n
        byte_to_char_start[bi] = len(norm_text)

        # Some special/multi-byte tokens may not cover exact char boundaries;
        # we clamp to the nearest valid char boundary.
        token_bytes = self._tk.decode_tokens_bytes(ids)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for tb in token_bytes:
            start_b = pos
            end_b = pos + len(tb)
            if end_b > len(text_bytes):
                # Defensive: shouldn't happen if tokens cover text exactly.
                end_b = len(text_bytes)
            s_char = byte_to_char_start[start_b]
            e_char = byte_to_char_start[end_b] if end_b < len(byte_to_char_start) else len(norm_text)
            if e_char < s_char:
                e_char = s_char
            offsets.append((s_char, e_char))
            pos = end_b
        return offsets


def load_moe_llava_tokenizer(model_path: str) -> OffsetTokenizerShim:
    """Load the Arcade100kTokenizer for MoE-LLaVA and wrap it with offset support.

    Robust to the upstream stabilityai tokenizer_config 404 by bypassing
    AutoTokenizer entirely.

    For non-StableLM variants (Phi2, Qwen), we delegate to AutoTokenizer —
    those have standard HF fast tokenizers that support return_offsets_mapping
    natively.
    """
    is_stablelm = "stablelm" in model_path.lower()

    if not is_stablelm:
        # Phi2 / Qwen path: standard HF fast tokenizer.
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="right",
            use_fast=True,
        )

    project_root = _find_project_root()
    _ensure_vendor_on_path(project_root)

    # Now import the vendored class.
    from moellava.model.language_model.stablelm.tokenization_arcade100k import (
        Arcade100kTokenizer,
    )

    snap_dir = _resolve_snapshot_dir(model_path)
    tok = Arcade100kTokenizer.from_pretrained(
        str(snap_dir), use_fast=False, padding_side="right"
    )
    return OffsetTokenizerShim(tok)
