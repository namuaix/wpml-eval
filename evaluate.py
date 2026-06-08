#!/usr/bin/env python3
"""
WPML-Eval — minimal evaluation harness.

Downloads the eval dataset from HuggingFace, calls an OpenAI-compatible
chat-completions endpoint (e.g. vLLM `serve`), and computes the 5-axis
weighted WordprocessingML conversion score.

Usage:
    # 1) Serve a model (e.g. vLLM)
    vllm serve namuai-x/MapleTree-1.0-8B --port 8000 --max-model-len 32768

    # 2) Run the evaluation
    python evaluate.py \\
        --model namuai-x/MapleTree-1.0-8B \\
        --base-url http://127.0.0.1:8000/v1 \\
        --num-samples 200

Output:
    output/results.jsonl   — per-sample scores
    output/summary.json    — aggregate metrics
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List

from prompts import WORDML_STOP_MARKER, build_prompt
from scoring import evaluate_completion


# ─── Visible text extractor from HTML (for S_text reference) ────────────
class _VisibleTextExtractor(HTMLParser):
    """Strip HTML, preserve paragraph boundaries, return visible text."""

    BLOCK_TAGS = {
        "p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "tr", "br", "table", "thead", "tbody", "section", "article",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.buf: List[str] = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._in_script = True
        if tag in self.BLOCK_TAGS:
            self.buf.append("\n\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._in_script = False
        if tag in self.BLOCK_TAGS:
            self.buf.append("\n\n")

    def handle_data(self, data):
        if not self._in_script:
            self.buf.append(data)

    def get_text(self) -> str:
        s = "".join(self.buf)
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r"\n{2,}", "\n\n", s)
        return s.strip()


def html_visible_text(html_text: str) -> str:
    ext = _VisibleTextExtractor()
    ext.feed(html_text)
    return ext.get_text()


# ─── HF dataset download ────────────────────────────────────────────────
def download_dataset(local_dir: Path) -> Path:
    """Download the wpml-eval-govdocs dataset from HuggingFace."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("[error] pip install huggingface_hub")
    print(f"[info] downloading timtkddn/wpml-eval-govdocs → {local_dir}")
    path = snapshot_download(
        repo_id="timtkddn/wpml-eval-govdocs",
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    return Path(path)


def load_samples(dataset_root: Path, num_samples: int, buckets: List[str]) -> List[Dict[str, Any]]:
    """Collect samples across token buckets. Stratified up to `num_samples` total."""
    samples: List[Dict[str, Any]] = []
    per_bucket = max(1, num_samples // max(1, len(buckets)))
    for bucket in buckets:
        html_dir = dataset_root / bucket / "Govdocs1_html"
        xml_dir = dataset_root / bucket / "Govdocs1_xml"
        if not html_dir.exists() or not xml_dir.exists():
            print(f"[warn] missing {bucket} — skipping")
            continue
        bucket_items = []
        for h in sorted(html_dir.glob("*.html")):
            x = xml_dir / f"{h.stem}.xml"
            if x.exists():
                bucket_items.append({
                    "sample_id": h.stem,
                    "bucket": bucket,
                    "html_path": str(h),
                    "xml_path": str(x),
                })
            if len(bucket_items) >= per_bucket:
                break
        samples.extend(bucket_items)
    return samples[:num_samples]


# ─── OpenAI-compatible API call ─────────────────────────────────────────
def call_chat_completion(
    base_url: str,
    model: str,
    user_content: str,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    timeout: int = 300,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stop": [WORDML_STOP_MARKER],
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"]


# ─── Worker ─────────────────────────────────────────────────────────────
def process_sample(
    sample: Dict[str, Any],
    base_url: str,
    model: str,
    prompt_variant: str,
    max_tokens: int,
) -> Dict[str, Any]:
    html_text = Path(sample["html_path"]).read_text(encoding="utf-8", errors="ignore")
    gold_xml = Path(sample["xml_path"]).read_text(encoding="utf-8", errors="ignore")
    source_visible_text = html_visible_text(html_text)

    prompt = build_prompt(prompt_variant, html_text)
    try:
        completion = call_chat_completion(base_url, model, prompt, max_tokens=max_tokens)
        error = None
    except Exception as e:
        completion = ""
        error = f"{type(e).__name__}: {e}"

    scores = evaluate_completion(completion, gold_xml, source_visible_text)
    return {
        "sample_id": sample["sample_id"],
        "bucket": sample["bucket"],
        "prompt_variant": prompt_variant,
        "completion_length": len(completion),
        "error": error,
        **scores,
    }


# ─── Aggregation ────────────────────────────────────────────────────────
def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mean(key: str) -> float:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "n": len(rows),
        "avg_final_score": mean("final_score"),
        "avg_structure_score": mean("structure_score"),
        "avg_paragraph_score": mean("paragraph_score"),
        "avg_run_score": mean("run_score"),
        "avg_text_preservation_score": mean("text_preservation_score"),
        "valid_xml_rate": round(sum(1 for r in rows if r.get("xml_valid")) / len(rows), 4) if rows else 0.0,
        "errors": sum(1 for r in rows if r.get("error")),
    }


# ─── Main ───────────────────────────────────────────────────────────────
DEFAULT_BUCKETS = [
    "1k-3k_tokens", "3k-4k_tokens", "4k-5k_tokens", "5k-6k_tokens", "6k-7k_tokens",
    "7k-8k_tokens", "8k-9k_tokens", "9k-10k_tokens", "10k-11k_tokens", "12k-13k_tokens",
]


def main():
    ap = argparse.ArgumentParser(description="WPML-Eval — minimal evaluation harness")
    ap.add_argument("--model", required=True, help="model id (e.g. namuai-x/MapleTree-1.0-8B)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1",
                    help="OpenAI-compatible API base URL")
    ap.add_argument("--dataset-dir", default="./dataset",
                    help="local path to wpml-eval-govdocs (auto-downloads if missing)")
    ap.add_argument("--output-dir", default="./output", help="result output directory")
    ap.add_argument("--num-samples", type=int, default=100, help="total sample budget")
    ap.add_argument("--prompt-variants", nargs="+", default=["one_step"],
                    choices=["one_step", "two_step"],
                    help="prompt variants to evaluate per sample")
    ap.add_argument("--buckets", nargs="+", default=DEFAULT_BUCKETS,
                    help="token-length buckets to use")
    ap.add_argument("--workers", type=int, default=4, help="concurrent API calls")
    ap.add_argument("--max-tokens", type=int, default=8192, help="max generation tokens")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists() or not any(dataset_dir.iterdir()):
        dataset_dir = download_dataset(dataset_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(dataset_dir, args.num_samples, args.buckets)
    print(f"[info] {len(samples)} samples across {len(args.buckets)} buckets")
    print(f"[info] prompt variants: {args.prompt_variants}")

    work = [(s, v) for s in samples for v in args.prompt_variants]
    print(f"[info] total work items: {len(work)} (samples × variants)")

    results: List[Dict[str, Any]] = []
    results_path = output_dir / "results.jsonl"
    t0 = time.time()
    done = 0
    with results_path.open("w", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(process_sample, s, args.base_url, args.model, v, args.max_tokens): (s, v)
                for s, v in work
            }
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                done += 1
                if done % 10 == 0 or done == len(work):
                    el = time.time() - t0
                    print(f"  {done}/{len(work)} elapsed={el:.0f}s "
                          f"avg_final={aggregate(results)['avg_final_score']:.4f}")

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "prompt_variants": args.prompt_variants,
        "buckets": args.buckets,
        "elapsed_seconds": round(time.time() - t0, 1),
        "weights": {
            "S_xml": 0.15, "S_structure": 0.25, "S_paragraph": 0.25,
            "S_run": 0.15, "S_text": 0.20,
            "S_structure_components": {"required": 0.4, "hierarchy": 0.4, "allowed": 0.2},
        },
        "overall": aggregate(results),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f" model        : {args.model}")
    print(f" samples      : {len(results)}")
    print(f" avg_final    : {summary['overall']['avg_final_score']:.4f}")
    print(f" structure    : {summary['overall']['avg_structure_score']:.4f}")
    print(f" paragraph    : {summary['overall']['avg_paragraph_score']:.4f}")
    print(f" run          : {summary['overall']['avg_run_score']:.4f}")
    print(f" text_preserv : {summary['overall']['avg_text_preservation_score']:.4f}")
    print(f" valid_xml    : {summary['overall']['valid_xml_rate']:.4f}")
    print(f" errors       : {summary['overall']['errors']}")
    print(f" results      : {results_path}")
    print(f" summary      : {summary_path}")


if __name__ == "__main__":
    main()
