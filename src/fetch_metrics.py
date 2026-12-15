"""Pull per-question scores out of Nous Research's public eval datasets.

Each `eval-<model>` dataset on Hugging Face has one config per benchmark. The
`*_groups` config holds one row per question, with a `metric` struct that
already contains pass@1 over the sampled responses. This script reads only the
columns it needs (`doc.id`, `doc.gold_index`, `metric`, and the output-token
count) straight out of the remote Parquet file, so each read is kilobytes
rather than megabytes.

Output: data/raw/<variant>__<bench>.json and a byte-cost log.
"""
import json
import os
import sys
import time

import pyarrow.parquet as pq
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_parquet import open_remote  # noqa: E402

ORG = "NousResearch"
BASE = "https://huggingface.co/datasets/{org}/{ds}/resolve/refs%2Fconvert%2Fparquet/{cfg}/latest/{fn}"

VARIANTS = [
    "Hermes-4-14B-reasoning",
    "Hermes-4-14B-nonreasoning",
    "Hermes-4-70B-reasoning",
    "Hermes-4-70B-nonreasoning",
    "Hermes-4-405B-reasoning",
    "Hermes-4-405B-nonreasoning",
    "Hermes-4.3-36B",
    "Cogito-v2-preview-70B-reasoning",
    "Cogito-v2-preview-70B-nonreasoning",
    "Cogito-v2-preview-405B-reasoning",
    "Cogito-v2-preview-405B-nonreasoning",
    "Qwen3-14B-reasoning",
    "Qwen3-14B-nonreasoning",
    "Qwen3-235B-A22B-reasoning",
    "Qwen3-235B-A22B-nonreasoning",
    "DeepSeek-V3-0324",
    "DeepSeek-R1-0528",
]

BENCHMARKS = [
    "aime24",
    "aime25",
    "bbh_generative",
    "drop_generative_nous",
    "gpqa_diamond",
    "ifeval",
    "math_500",
    "mmlu_pro",
    "musr_generative",
    "obqa_generative",
    "simpleqa_nous",
]

COLUMNS = ["doc.id", "doc.gold_index", "metric", "model_response.output_tokens"]


def pick_score(metric):
    """Choose one scalar score per question.

    Prefers the pass@1 computed over the most samples. Skips list-valued fields
    (IFEval reports per-instruction flags that way) and prefers the strict
    variant when a benchmark reports both strict and loose.
    """
    candidates = []
    for key, value in metric.items():
        if value is None or isinstance(value, (list, tuple, dict, str)):
            continue
        n = 1
        if "_samples" in key:
            try:
                n = int(key.split(":")[-1].split("_")[0])
            except ValueError:
                n = 1
        candidates.append((-n, 0 if "strict" in key else 1, key, n))
    if not candidates:
        return None, None
    candidates.sort()
    return candidates[0][2], candidates[0][3]


def total_tokens(cell):
    """Flatten whatever the output-token column holds into one integer."""
    if cell is None:
        return None
    out = 0
    stack = [cell]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, (int, float)):
            out += int(item)
    return out


def parquet_files(dataset, config, session):
    url = "https://datasets-server.huggingface.co/parquet?dataset=%s/%s&config=%s" % (
        ORG,
        dataset,
        config,
    )
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    return [(f["filename"], f.get("size", 0)) for f in resp.json()["parquet_files"]]


def fetch_one(variant, bench, session, outdir):
    dataset = "eval-" + variant
    config = bench + "_groups"
    out_path = os.path.join(outdir, "%s__%s.json" % (variant, bench))
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as handle:
            return json.load(handle), 0

    rows, pulled, full_size = [], 0, 0
    score_key, score_n = None, None
    for filename, size in parquet_files(dataset, config, session):
        full_size += size
        url = BASE.format(org=ORG, ds=dataset, cfg=config, fn=filename)
        buffered, raw = open_remote(url, session=session)
        table = pq.ParquetFile(buffered).read(columns=COLUMNS)
        for row in table.to_pylist():
            metric = row.get("metric") or {}
            if score_key is None:
                score_key, score_n = pick_score(metric)
            if score_key is None or metric.get(score_key) is None:
                continue
            doc = row.get("doc") or {}
            rows.append(
                {
                    "item": str(doc.get("id")),
                    "score": float(metric[score_key]),
                    "tokens": total_tokens((row.get("model_response") or {}).get("output_tokens")),
                }
            )
        pulled += raw.bytes_read
        buffered.close()

    record = {
        "variant": variant,
        "benchmark": bench,
        "score_key": score_key,
        "samples_per_item": score_n,
        "n_items": len(rows),
        "bytes_pulled": pulled,
        "bytes_full_file": full_size,
        "rows": rows,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    return record, pulled


def main():
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
    os.makedirs(outdir, exist_ok=True)
    session = requests.Session()
    log, total = [], 0
    started = time.time()
    for variant in VARIANTS:
        for bench in BENCHMARKS:
            try:
                record, pulled = fetch_one(variant, bench, session, outdir)
            except Exception as exc:  # keep going; note the gap
                print("FAIL %s %s: %s" % (variant, bench, exc))
                log.append({"variant": variant, "benchmark": bench, "error": str(exc)})
                continue
            total += pulled
            log.append(
                {
                    "variant": variant,
                    "benchmark": bench,
                    "n_items": record["n_items"],
                    "bytes_pulled": pulled,
                    "bytes_full_file": record.get("bytes_full_file", 0),
                }
            )
            print("%-34s %-22s items=%-6d bytes=%s" % (variant, bench, record["n_items"], pulled))
    print("total bytes pulled: %d in %.0fs" % (total, time.time() - started))
    with open(os.path.join(outdir, "_fetch_log.json"), "w", encoding="utf-8") as handle:
        json.dump({"total_bytes_pulled": total, "entries": log}, handle, indent=1)


if __name__ == "__main__":
    main()
