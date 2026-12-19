"""M2 file parsing, gold target reconstruction, and BEA/FCE JSON sentence extraction."""

import json
import pathlib
import re
from dataclasses import dataclass
from typing import Iterator

from pasqualina.tokenization import detokenize_m2_sentence, get_spacy_tokenizer


@dataclass
class M2Sentence:
    index: int
    orig_pretok: str
    orig_detok: str
    gold_pretok: str
    gold_detok: str
    edits_by_coder: dict[int, list[tuple[int, int, str, str]]]
    is_clean_coder0: bool
    is_clean_all_coders: bool
    raw_block: str


def parse_m2_file(m2_path: str | pathlib.Path) -> list[M2Sentence]:
    text = pathlib.Path(m2_path).read_text(encoding="utf-8")
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    results: list[M2Sentence] = []
    for idx, block in enumerate(blocks):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("S "):
            continue
        orig_toks = lines[0][2:].split()
        edits_by_coder: dict[int, list[tuple[int, int, str, str]]] = {}
        for line in lines[1:]:
            if not line.startswith("A "):
                continue
            parts = line[2:].split("|||")
            s, e = map(int, parts[0].split())
            etype = parts[1]
            cor = parts[2]
            cid = int(parts[5])
            edits_by_coder.setdefault(cid, [])
            if etype != "noop":
                edits_by_coder[cid].append((s, e, etype, cor))
        if not edits_by_coder:
            edits_by_coder[0] = []
        coder0_edits = edits_by_coder.get(0, [])
        toks = list(orig_toks)
        for s, e, _etype, cor in sorted(
            coder0_edits, key=lambda x: (x[0], x[1]), reverse=True
        ):
            cor_toks = cor.split() if cor else []
            toks[s:e] = cor_toks
        orig_pretok = " ".join(orig_toks)
        gold_pretok = " ".join(toks)
        results.append(
            M2Sentence(
                index=idx,
                orig_pretok=orig_pretok,
                orig_detok=detokenize_m2_sentence(orig_pretok),
                gold_pretok=gold_pretok,
                gold_detok=detokenize_m2_sentence(gold_pretok),
                edits_by_coder=edits_by_coder,
                is_clean_coder0=(len(coder0_edits) == 0),
                is_clean_all_coders=all(len(v) == 0 for v in edits_by_coder.values()),
                raw_block=block,
            )
        )
    return results


def filter_m2_file(
    m2_path: str | pathlib.Path,
    keep_indices: list[int],
    out_path: str | pathlib.Path,
) -> int:
    """Write a subset of M2 blocks matching keep_indices to out_path."""
    sents = parse_m2_file(m2_path)
    keep = set(keep_indices)
    kept_blocks = [s.raw_block for s in sents if s.index in keep]
    pathlib.Path(out_path).write_text("\n\n".join(kept_blocks) + "\n", encoding="utf-8")
    return len(kept_blocks)


_BEA_NORM_DICT = str.maketrans(
    {
        "’": "'",
        "´": "'",
        "‘": "'",
        "′": "'",
        "`": "'",
        "“": '"',
        "”": '"',
        "˝": '"',
        "¨": '"',
        "„": '"',
        "–": "-",
        "—": "-",
        "―": "-",
        "\u200b": " ",
        "\u00a0": " ",
    }
)


def extract_pairs_from_bea_json(
    json_path: str | pathlib.Path,
    source_name: str,
    l1_filter: str | None = None,
) -> Iterator[dict]:
    """Extract naturally formatted detokenized sentence pairs from W&I or FCE JSON.

    Uses character-level edits directly on original paragraphs and splits paragraphs
    into sentences with spaCy sentencizer, preserving exact document IDs and L1 metadata.
    """
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    with open(json_path, encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            rec = json.loads(line)
            doc_id = str(rec.get("id", f"{source_name}_{doc_idx}"))
            l1 = rec.get("l1")
            cefr = rec.get("cefr")
            if l1_filter is not None and l1 != l1_filter:
                continue
            text = rec["text"].translate(_BEA_NORM_DICT)
            if not rec.get("edits"):
                continue
            # Use coder 0
            coder_id, raw_edits = rec["edits"][0]
            # Validate & sort non-overlapping char edits
            edits = sorted(
                [(int(e[0]), int(e[1]), "" if e[2] is None else str(e[2]).translate(_BEA_NORM_DICT)) for e in raw_edits],
                key=lambda x: (x[0], x[1]),
            )
            # Split into paragraphs keeping char offsets
            offset = 0
            for para in text.split("\n"):
                p_start = offset
                p_end = offset + len(para)
                offset = p_end + 1
                if not para.strip():
                    continue
                doc = nlp(para)
                for sent_i, sent in enumerate(doc.sents):
                    s_abs_start = p_start + sent.start_char
                    s_abs_end = p_start + sent.end_char
                    orig_s = text[s_abs_start:s_abs_end].strip()
                    if not orig_s:
                        continue
                    # Adjust exact trimmed bounds
                    lead = len(text[s_abs_start:s_abs_end]) - len(text[s_abs_start:s_abs_end].lstrip())
                    trail = len(text[s_abs_start:s_abs_end]) - len(text[s_abs_start:s_abs_end].rstrip())
                    a_start = s_abs_start + lead
                    a_end = s_abs_end - trail
                    # Find edits strictly within [a_start, a_end]
                    sent_edits = []
                    crosses_boundary = False
                    for es, ee, rep in edits:
                        if ee < a_start or es > a_end:
                            continue
                        if es < a_start or ee > a_end:
                            crosses_boundary = True
                            break
                        sent_edits.append((es - a_start, ee - a_start, rep))
                    if crosses_boundary:
                        continue
                    # Apply character edits right-to-left
                    cor_s = orig_s
                    for es, ee, rep in sorted(sent_edits, key=lambda x: (x[0], x[1]), reverse=True):
                        cor_s = cor_s[:es] + rep + cor_s[ee:]
                    # Normalize internal whitespace
                    orig_s = re.sub(r"\s+", " ", orig_s).strip()
                    cor_s = re.sub(r"\s+", " ", cor_s).strip()
                    if not orig_s or not cor_s:
                        continue
                    yield {
                        "id": f"{source_name}_{doc_id}_p{p_start}_s{sent_i}",
                        "doc_id": f"{source_name}:{doc_id}",
                        "source": source_name,
                        "l1": l1,
                        "cefr": cefr,
                        "x": orig_s,
                        "y_chosen": cor_s,
                        "is_clean": (orig_s == cor_s),
                        "num_char_edits": len(sent_edits),
                    }
