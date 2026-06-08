"""
WPML evaluation scoring — 5-axis weighted score with 3-component structure decomposition.

Definitions (from official benchmark `benchmark_wordprocessingml.py`):

    S_final = 0.15 · S_xml
            + 0.25 · S_structure
            + 0.25 · S_paragraph
            + 0.15 · S_run
            + 0.20 · S_text

    S_structure = 0.4 · S_required + 0.4 · S_hierarchy + 0.2 · S_allowed

    S_paragraph / S_run = 0.5 · count_score + 0.5 · alignment_score
    S_text = 1.00 (exact) | 0.97 (normalized-exact) | seq_similarity (otherwise)
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ─── Tag sets ─────────────────────────────────────────────────────────────
ALLOWED_TAGS = {
    "w:document", "w:body", "w:p", "w:pPr",
    "w:r", "w:rPr", "w:t", "w:sectPr",
}
REQUIRED_TAGS = ["w_document", "w_body", "w_p", "w_r", "w_t"]

ALLOWED_CHILDREN = {
    "w_document": {"w_body"},
    "w_body": {"w_p", "w_sectPr"},
    "w_p": {"w_pPr", "w_r"},
    "w_r": {"w_rPr", "w_t"},
    "w_pPr": set(),
    "w_rPr": set(),
    "w_t": set(),
    "w_sectPr": set(),
}

# Weights
W_XML, W_STRUCT, W_PARA, W_RUN, W_TEXT = 0.15, 0.25, 0.25, 0.15, 0.20
W_REQ, W_HIER, W_ALLOW = 0.4, 0.4, 0.2


# ─── XML parse helpers ────────────────────────────────────────────────────
_NAMESPACE_RE = re.compile(r"\sxmlns(:\w+)?=\"[^\"]*\"")


def extract_xml_block(text: str) -> str:
    """Substring from first '<?xml' to last '</w:document>' (inclusive)."""
    start = text.find("<?xml")
    if start < 0:
        start = text.find("<w:document")
        if start < 0:
            return ""
    end = text.rfind("</w:document>")
    if end < 0:
        return ""
    return text[start : end + len("</w:document>")]


def parse_wordml_xml(xml_text: str) -> Tuple[Optional[ET.Element], bool]:
    """Parse a WPML-like XML string into an ElementTree, normalizing `w:` namespace.

    Returns (root_element, is_well_formed). On parse failure returns (None, False).
    """
    if not xml_text.strip():
        return None, False
    # Strip xmlns attributes (we only care about tag names) and replace ':' with '_'
    text = _NAMESPACE_RE.sub("", xml_text)
    text = re.sub(r"<(/?)w:", r"<\1w_", text)
    text = re.sub(r"<\?xml[^?]*\?>", "", text).strip()
    try:
        root = ET.fromstring(text)
        return root, True
    except ET.ParseError:
        return None, False


def iter_elements(root: ET.Element) -> Iterable[ET.Element]:
    yield root
    for child in list(root):
        yield from iter_elements(child)


# ─── Individual score functions ───────────────────────────────────────────
def allowed_tag_score(xml_text: str) -> float:
    """Fraction of tag tokens (opening + closing) that belong to ALLOWED_TAGS."""
    names = re.findall(r"<\s*/?\s*([A-Za-z_][\w:.-]*)", xml_text)
    tags = [n for n in names if not n.startswith("?xml")]
    if not tags:
        return 0.0
    return sum(1 for t in tags if t in ALLOWED_TAGS) / len(tags)


def required_tag_score(root: Optional[ET.Element]) -> float:
    """Fraction of REQUIRED_TAGS (5) actually present in the output."""
    if root is None:
        return 0.0
    present = {elem.tag for elem in iter_elements(root)}
    return sum(1 for t in REQUIRED_TAGS if t in present) / len(REQUIRED_TAGS)


def hierarchy_score(root: Optional[ET.Element]) -> float:
    """Fraction of (parent, child) edges that satisfy the allowed_children rule.

    Returns 0 if root != w:document or no edges checked.
    """
    if root is None or root.tag != "w_document":
        return 0.0
    checked = valid = 0
    for elem in iter_elements(root):
        allowed = ALLOWED_CHILDREN.get(elem.tag)
        if allowed is None:
            continue
        for child in list(elem):
            checked += 1
            if child.tag in allowed:
                valid += 1
    return valid / checked if checked else 0.0


def structure_score(root: Optional[ET.Element], xml_text: str) -> float:
    return round(
        W_REQ * required_tag_score(root)
        + W_HIER * hierarchy_score(root)
        + W_ALLOW * allowed_tag_score(xml_text),
        4,
    )


def extract_paragraphs_and_runs(root: Optional[ET.Element]) -> Tuple[List[str], List[List[str]]]:
    """Walk root and collect paragraph texts and per-paragraph run texts."""
    paragraphs: List[str] = []
    runs_by_para: List[List[str]] = []
    if root is None:
        return paragraphs, runs_by_para
    for p in root.iter("w_p"):
        runs: List[str] = []
        for r in p.iter("w_r"):
            text = "".join(t.text or "" for t in r.iter("w_t"))
            if text.strip():
                runs.append(text)
        paragraphs.append("".join(runs))
        runs_by_para.append(runs)
    return paragraphs, runs_by_para


def _split_runs_heuristic(paragraph_text: str) -> List[str]:
    """Split a paragraph into runs at sentence-ending punctuation."""
    parts = re.split(r"(?<=[.!?;:,])\s+|\n+", paragraph_text)
    return [p.strip() for p in parts if p.strip()]


def _seq_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def paragraph_score(gold_paragraphs: List[str], pred_paragraphs: List[str]) -> float:
    n_g, n_p = len(gold_paragraphs), len(pred_paragraphs)
    if n_g == 0 and n_p == 0:
        return 1.0
    count = max(0.0, 1.0 - abs(n_g - n_p) / max(n_g, n_p)) if max(n_g, n_p) else 0.0
    sims = [_seq_similarity(g, p) for g, p in zip(gold_paragraphs, pred_paragraphs)]
    align = sum(sims) / len(sims) if sims else 0.0
    return round(0.5 * count + 0.5 * align, 4)


def run_score(gold_paragraphs: List[str], pred_runs_by_para: List[List[str]]) -> float:
    gold_runs_by_para = [_split_runs_heuristic(p) for p in gold_paragraphs]
    para_scores: List[float] = []
    for g_runs, p_runs in zip(gold_runs_by_para, pred_runs_by_para):
        if not g_runs and not p_runs:
            para_scores.append(1.0)
            continue
        if not g_runs or not p_runs:
            para_scores.append(0.0)
            continue
        count = max(0.0, 1.0 - abs(len(g_runs) - len(p_runs)) / max(len(g_runs), len(p_runs)))
        sims = [_seq_similarity(g, p) for g, p in zip(g_runs, p_runs)]
        align = sum(sims) / len(sims) if sims else 0.0
        para_scores.append(0.5 * count + 0.5 * align)
    return round(sum(para_scores) / len(para_scores) if para_scores else 0.0, 4)


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def text_preservation_score(source_visible_text: str, generated_paragraphs: List[str]) -> float:
    generated = "\n\n".join(generated_paragraphs)
    if generated == source_visible_text:
        return 1.0
    if _normalize_text(generated) == _normalize_text(source_visible_text):
        return 0.97
    return round(_seq_similarity(source_visible_text, generated), 4)


# ─── Top-level evaluate ───────────────────────────────────────────────────
def evaluate_completion(
    completion: str,
    gold_xml: str,
    source_visible_text: str,
) -> Dict[str, Any]:
    """Evaluate a single completion against gold WPML + source text.

    Returns a dict with all 5 sub-scores and the final weighted score.
    """
    xml_text = extract_xml_block(completion)
    root, valid_xml = parse_wordml_xml(xml_text)
    gold_root, _ = parse_wordml_xml(gold_xml)

    gold_paragraphs, _ = extract_paragraphs_and_runs(gold_root)
    pred_paragraphs, pred_runs = extract_paragraphs_and_runs(root)

    s_xml = 1.0 if valid_xml else 0.0
    s_struct = structure_score(root, xml_text)
    s_para = paragraph_score(gold_paragraphs, pred_paragraphs)
    s_run = run_score(gold_paragraphs, pred_runs)
    s_text = text_preservation_score(source_visible_text, pred_paragraphs)

    s_final = round(
        W_XML * s_xml
        + W_STRUCT * s_struct
        + W_PARA * s_para
        + W_RUN * s_run
        + W_TEXT * s_text,
        4,
    )

    return {
        "xml_valid": bool(valid_xml),
        "structure_score": s_struct,
        "paragraph_score": s_para,
        "run_score": s_run,
        "text_preservation_score": s_text,
        "final_score": s_final,
    }
