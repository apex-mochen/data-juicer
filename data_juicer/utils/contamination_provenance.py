"""Stable score provenance for benchmark contamination audits."""

import hashlib
import json
import unicodedata

import numpy as np


def contamination_provenance_key(ratio_key):
    return f"{ratio_key}_provenance"


def contamination_reference_key(ratio_key):
    return f"{ratio_key}_reference_provenance"


def contamination_reference_provenance(
    reference, *, text_key, reference_text_key, ngram_size, lowercase, normalize_whitespace, tokenization="char"
):
    """Bind scores to exact reference bytes and the settings needed to verify them."""
    digest = hashlib.sha256()
    with open(reference, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    settings = {
        "version": "benchmark-reference-evidence-v1",
        "reference_sha256": digest.hexdigest(),
        "text_key": text_key,
        "reference_text_key": reference_text_key,
        "ngram_size": ngram_size,
        "tokenization": tokenization,
        "lowercase": lowercase,
        "normalize_whitespace": normalize_whitespace,
        "unicode_version": unicodedata.unidata_version,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def contamination_score_provenance(index, settings):
    """Identify the effective reference index and the settings used to score rows."""
    # Bump the version when an overlap calculation changes the score semantics.
    metadata = {"version": "distinct-benchmark-ngram-overlap-v1", "settings": settings}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.ascontiguousarray(index, dtype="<u8"))
    return digest.hexdigest()
