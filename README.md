# wpml-eval

Minimal evaluation harness for **HTML → WordprocessingML (WPML)** document conversion.

Calls an OpenAI-compatible chat-completions endpoint (e.g. `vllm serve`) and
scores the model's output against gold WPML using a 5-axis weighted metric.

## Score definition

```
S_final = 0.15 · S_xml
        + 0.25 · S_structure   # 0.4·R + 0.4·H + 0.2·A
        + 0.25 · S_paragraph
        + 0.15 · S_run
        + 0.20 · S_text
```

| Sub-score | Meaning |
|---|---|
| `S_xml` | output is well-formed XML (binary 0/1) |
| `S_structure` | weighted sum of required-tag presence, parent-child hierarchy validity, allowed-tag rate |
| `S_paragraph` | paragraph count + sequence-similarity alignment with gold |
| `S_run` | per-paragraph run count + alignment (gold runs auto-split heuristically) |
| `S_text` | visible-text preservation (1.0 exact / 0.97 whitespace-normalized / similarity otherwise) |

Allowed tag set (8 tags):
`w:document`, `w:body`, `w:p`, `w:pPr`, `w:r`, `w:rPr`, `w:t`, `w:sectPr`

## Quick start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Serve a model

Any OpenAI-compatible `chat/completions` server works. With vLLM:

```bash
vllm serve namuai-x/MapleTree-1.0-8B \
  --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9
```

### 3. Run evaluation

```bash
python evaluate.py \
  --model namuai-x/MapleTree-1.0-8B \
  --base-url http://127.0.0.1:8000/v1 \
  --num-samples 100
```

On first run the script downloads the evaluation dataset
[`timtkddn/wpml-eval-govdocs`](https://huggingface.co/datasets/timtkddn/wpml-eval-govdocs)
(~110MB) into `./dataset/`.

### 4. Inspect results

```
output/
├── results.jsonl    # per-sample scores (one JSON object per line)
└── summary.json     # aggregate metrics (avg_final_score, avg_structure_score, ...)
```

## CLI options

```
--model              model id (required)
--base-url           OpenAI-compatible endpoint (default: http://127.0.0.1:8000/v1)
--dataset-dir        local dataset path (default: ./dataset, auto-downloads if missing)
--output-dir         output directory (default: ./output)
--num-samples        total sample budget across buckets (default: 100)
--prompt-variants    one_step | two_step (one or both, default: one_step)
--buckets            token-length buckets to evaluate (default: 10 buckets 1k-3k ~ 12k-13k)
--workers            concurrent API calls (default: 4)
--max-tokens         max generation tokens (default: 8192)
```

## Repository layout

```
wpml-eval/
├── README.md
├── requirements.txt
├── prompts.py       # HTML→WPML system prompts (one_step, two_step) + sentinel
├── scoring.py       # 5-axis scorer + structure 3-component decomposition
└── evaluate.py      # CLI entry point — download, call API, score, aggregate
```

The evaluation logic is intentionally minimal: ~3 files, ~600 lines total,
Python 3.10+ stdlib + `huggingface_hub` only.

## Dataset

[`timtkddn/wpml-eval-govdocs`](https://huggingface.co/datasets/timtkddn/wpml-eval-govdocs)
contains stratified samples from the Govdocs1 corpus, organized into 10 token-length buckets
(`1k-3k_tokens`, …, `12k-13k_tokens`). Each bucket provides:

```
{bucket}/
├── Govdocs1_html/{id}.html   # input HTML
├── Govdocs1_xml/{id}.xml     # gold WordprocessingML
└── Govdocs1_doc/{id}.doc     # original .doc (reference only)
```

The default manifest uses 200 samples per bucket = 2,000 documents total.

## Reference scores

Reference numbers from `namuai-x/MapleTree-1.0-8B` (8B, single-step prompt):

| Metric | Score |
|---|---:|
| `avg_final_score` | 0.9611 |
| `avg_structure_score` | 0.9992 |
| `avg_paragraph_score` | 0.9964 |
| `avg_run_score` | 0.7561 |
| `avg_text_preservation_score` | 0.9948 |
| `valid_xml_rate` | 0.999 |

## License

Apache-2.0
