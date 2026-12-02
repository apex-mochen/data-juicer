"""Compare book-length evidence scoring with exhaustive per-line intersections on small tiles."""

import hashlib
import json
import random
import tempfile
import unicodedata
from pathlib import Path
from unittest.mock import patch

from tools.postprocess import contamination_reference_evidence as evidence


def normalize(value, lowercase, whitespace):
    value = unicodedata.normalize("NFKC", value)
    value = value.lower() if lowercase else value
    return " ".join(value.split()) if whitespace else value


def main():
    rng = random.Random(791)
    alphabet = " aB3＠\t界😀 İ"
    cases = 0
    with tempfile.TemporaryDirectory() as root:
        reference = Path(root) / "reference.jsonl"
        for width in (19, 37):
            docs = ["".join(rng.choices(alphabet, k=n)) for n in (width - 1, width, width + 1, 4 * width + 3)]
            docs.append(docs[-1])
            raw = ("\n" + "\n".join(json.dumps({"text": doc}) for doc in docs) + "\n").encode()
            reference.write_bytes(raw)
            texts = ["", "not-found", docs[-1], *[doc[max(0, len(doc) // 2 - 9) : len(doc) // 2 + 14] for doc in docs]]
            for size in (1, 5, 6, 13, 32, 33):
                for lowercase in (False, True):
                    for whitespace in (False, True):
                        def grams(s):
                            n = normalize(s, lowercase, whitespace)
                            return {n[i : i + size] for i in range(len(n) - size + 1)}

                        per_line = [grams(s) for s in docs]
                        beyond = set.union(*per_line)
                        expected = []
                        for text in texts:
                            query = grams(text)
                            matches = [len(query & entry) for entry in per_line]
                            best = max(matches)
                            expected.append((
                                matches.index(best) + 2 if best else None,
                                best, best / len(query) if query else 0.0, len(beyond & query), len(query),
                            ))
                        with patch.object(evidence, "_REFERENCE_BATCH_CHARS", width):
                            rows, pooled, counts, digest = evidence.reference_evidence(
                                texts, reference, size, "text", lowercase=lowercase, normalize_whitespace=whitespace,
                            )
                        actual = [(row["reference_line"], row["matching_ngram_count"], row["overlap_ratio"], p, n)
                                  for row, p, n in zip(rows, pooled, counts, strict=True)]
                        assert actual == expected and digest == hashlib.sha256(raw).hexdigest()
                        cases += 1
    print(f"{cases} exhaustive comparisons passed")


if __name__ == "__main__":
    main()
