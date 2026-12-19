"""Calibrated data filtering, MinHash LSH deduplication, and 13-gram decontamination."""

import re
import unicodedata
from typing import Iterable, Sequence

from datasketch import MinHash, MinHashLSH
from rapidfuzz.distance import Levenshtein


def char_norm_levenshtein(a: str, b: str) -> float:
    sa = unicodedata.normalize("NFC", a)
    sb = unicodedata.normalize("NFC", b)
    denom = max(len(sa), len(sb), 1)
    return Levenshtein.distance(sa, sb) / denom


def passes_edit_minimality(x: str, y_chosen: str, max_short_tokens: int = 10) -> tuple[bool, float]:
    """Iris-calibrated char-level normalized Levenshtein rule.

    Threshold <= 0.35 for sentences >= 10 tokens, <= 0.50 for short sentences (<10 tokens).
    """
    d = char_norm_levenshtein(x, y_chosen)
    limit = 0.50 if len(x.split()) < max_short_tokens else 0.35
    return (d <= limit), d


def passes_rejected_sanity(
    x: str,
    y_chosen: str,
    y_rejected: str,
    nli_contra_rejected: float,
    min_delta: float = 0.15,
) -> tuple[bool, str]:
    """Verify y_rejected preserves meaning and is meaningfully farther from x than y_chosen."""
    if not y_rejected or not y_rejected.strip():
        return False, "empty_rejected"
    if unicodedata.normalize("NFC", y_rejected).strip() == unicodedata.normalize("NFC", y_chosen).strip():
        return False, "rejected_equals_chosen"
    if unicodedata.normalize("NFC", y_rejected).strip() == unicodedata.normalize("NFC", x).strip():
        return False, "rejected_equals_x"
    if nli_contra_rejected >= 0.50:
        return False, "rejected_meaning_changed"
    d_chosen = char_norm_levenshtein(x, y_chosen)
    d_rej = char_norm_levenshtein(x, y_rejected)
    if d_rej < d_chosen + min_delta and d_rej < max(d_chosen * 1.5, 0.15):
        return False, "rejected_not_far_enough"
    return True, "ok"


def _norm_words(text: str) -> list[str]:
    t = unicodedata.normalize("NFC", text).casefold()
    return re.findall(r"[a-z0-9']+", t)


def build_ngram_index(texts: Iterable[str], n: int = 13) -> set[tuple[str, ...]]:
    """Build an n-gram decontamination set from held-out eval corpora."""
    ngrams: set[tuple[str, ...]] = set()
    for t in texts:
        words = _norm_words(t)
        if len(words) < n:
            if len(words) >= 6:
                ngrams.add(tuple(words))
            continue
        for i in range(len(words) - n + 1):
            ngrams.add(tuple(words[i : i + n]))
    return ngrams


def is_contaminated(text: str, eval_ngrams: set[tuple[str, ...]], n: int = 13) -> bool:
    words = _norm_words(text)
    if len(words) < n:
        return len(words) >= 6 and tuple(words) in eval_ngrams
    for i in range(len(words) - n + 1):
        if tuple(words[i : i + n]) in eval_ngrams:
            return True
    return False


def minhash_deduplicate(
    records: Sequence[dict],
    key: str = "x",
    threshold: float = 0.80,
    num_perm: int = 128,
    shingle_k: int = 5,
) -> list[dict]:
    """Deduplicate records by exact normalized string + MinHash LSH word-shingles + 6-token prefix."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    seen_exact: set[str] = set()
    seen_prefix6: set[tuple[str, ...]] = set()
    kept: list[dict] = []

    for idx, rec in enumerate(records):
        val = rec[key]
        words = _norm_words(val)
        norm_str = " ".join(words)
        if not norm_str or norm_str in seen_exact:
            continue
        if len(words) >= 8:
            pref6 = tuple(words[:6])
            if pref6 in seen_prefix6:
                continue
        mh = MinHash(num_perm=num_perm)
        if len(words) >= shingle_k:
            for i in range(len(words) - shingle_k + 1):
                mh.update(" ".join(words[i : i + shingle_k]).encode("utf-8"))
        else:
            for w in words:
                mh.update(w.encode("utf-8"))
        if lsh.query(mh):
            continue
        lsh.insert(str(idx), mh)
        seen_exact.add(norm_str)
        if len(words) >= 8:
            seen_prefix6.add(tuple(words[:6]))
        kept.append(rec)
    return kept
