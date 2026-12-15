"""Turn the per-question eval scores into one item x model matrix and factor it.

Steps:
 1. Load data/raw/*.json and build a long table.
 2. Keep only benchmarks and questions present for every model variant.
 3. Report per-variant accuracy and paired reasoning vs non-reasoning deltas.
 4. Build the error matrix (1 - pass@1) and factor it with NMF. Pick the rank by
    held-out reconstruction error on masked entries, the same way a mutational
    signature rank gets picked.
 5. Describe each signature by the benchmarks and variants that load on it.

Everything lands in results/ as JSON and CSV.
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import NMF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
RESULTS = os.path.join(ROOT, "results")

PAIRS = [
    ("Hermes-4-14B", "Hermes-4-14B-reasoning", "Hermes-4-14B-nonreasoning"),
    ("Hermes-4-70B", "Hermes-4-70B-reasoning", "Hermes-4-70B-nonreasoning"),
    ("Hermes-4-405B", "Hermes-4-405B-reasoning", "Hermes-4-405B-nonreasoning"),
    ("Cogito-v2-70B", "Cogito-v2-preview-70B-reasoning", "Cogito-v2-preview-70B-nonreasoning"),
    ("Cogito-v2-405B", "Cogito-v2-preview-405B-reasoning", "Cogito-v2-preview-405B-nonreasoning"),
    ("Qwen3-14B", "Qwen3-14B-reasoning", "Qwen3-14B-nonreasoning"),
    ("Qwen3-235B-A22B", "Qwen3-235B-A22B-reasoning", "Qwen3-235B-A22B-nonreasoning"),
]


def load_raw():
    records = {}
    for name in sorted(os.listdir(RAW)):
        if name.startswith("_") or not name.endswith(".json"):
            continue
        with open(os.path.join(RAW, name), encoding="utf-8") as handle:
            rec = json.load(handle)
        if rec["n_items"] == 0:
            continue
        records[(rec["variant"], rec["benchmark"])] = rec
    return records


def build_matrix(records):
    """Return (keys, variants, matrix) over questions present for every variant."""
    variants = sorted({v for v, _ in records})
    benchmarks = sorted({b for _, b in records})
    benchmarks = [b for b in benchmarks if all((v, b) in records for v in variants)]

    keys, rows = [], []
    for bench in benchmarks:
        per_variant = {}
        for variant in variants:
            per_variant[variant] = {r["item"]: r["score"] for r in records[(variant, bench)]["rows"]}
        shared = set.intersection(*[set(d) for d in per_variant.values()])
        for item in sorted(shared):
            keys.append((bench, item))
            rows.append([per_variant[v][item] for v in variants])
    return keys, variants, np.asarray(rows, dtype=float), benchmarks


def accuracy_table(records, variants, benchmarks):
    table = {}
    for variant in variants:
        per_bench = {}
        for bench in benchmarks:
            scores = [r["score"] for r in records[(variant, bench)]["rows"]]
            per_bench[bench] = float(np.mean(scores))
        per_bench["_macro"] = float(np.mean([per_bench[b] for b in benchmarks]))
        table[variant] = per_bench
    return table


def token_table(records, variants, benchmarks):
    table = {}
    for variant in variants:
        per_bench = {}
        for bench in benchmarks:
            vals = [r["tokens"] for r in records[(variant, bench)]["rows"] if r["tokens"]]
            per_bench[bench] = float(np.mean(vals)) if vals else None
        table[variant] = per_bench
    return table


def pick_rank(errors, ranks, holdout=0.10, repeats=3, seed=0):
    """Mask a fraction of the entries, refit, and score the masked cells."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = errors.shape
    out = []
    for rank in ranks:
        rmses = []
        for rep in range(repeats):
            mask = rng.random((n_rows, n_cols)) < holdout
            if not mask.any():
                continue
            filled = errors.copy()
            col_means = np.where(mask, np.nan, errors)
            means = np.nanmean(col_means, axis=0)
            filled[mask] = np.take(means, np.where(mask)[1])
            model = NMF(n_components=rank, init="nndsvda", max_iter=1200, random_state=100 * rep + rank)
            W = model.fit_transform(filled)
            recon = W @ model.components_
            rmses.append(float(np.sqrt(np.mean((errors[mask] - recon[mask]) ** 2))))
        out.append({"rank": rank, "holdout_rmse": float(np.mean(rmses)), "runs": len(rmses)})
    return out


def main():
    os.makedirs(RESULTS, exist_ok=True)
    records = load_raw()
    keys, variants, scores, benchmarks = build_matrix(records)
    if not keys:
        print("no shared questions found; run fetch_metrics.py first")
        return 1

    errors = 1.0 - scores
    accs = accuracy_table(records, variants, benchmarks)
    tokens = token_table(records, variants, benchmarks)

    # Paired reasoning vs non-reasoning, on the shared question set.
    idx = {v: i for i, v in enumerate(variants)}
    bench_of = np.array([k[0] for k in keys])
    pairs_out = []
    for label, on, off in PAIRS:
        if on not in idx or off not in idx:
            continue
        delta_all = float(np.mean(scores[:, idx[on]] - scores[:, idx[off]]))
        per_bench = {}
        for bench in benchmarks:
            sel = bench_of == bench
            per_bench[bench] = float(np.mean(scores[sel, idx[on]] - scores[sel, idx[off]]))
        tok_on = np.mean([t for t in (tokens[on][b] for b in benchmarks) if t])
        tok_off = np.mean([t for t in (tokens[off][b] for b in benchmarks) if t])
        pairs_out.append(
            {
                "family": label,
                "reasoning": on,
                "nonreasoning": off,
                "delta_overall": delta_all,
                "delta_by_benchmark": per_bench,
                "benchmarks_helped": sum(1 for v in per_bench.values() if v > 0),
                "benchmarks_hurt": sum(1 for v in per_bench.values() if v < 0),
                "mean_output_tokens_reasoning": float(tok_on) if tok_on else None,
                "mean_output_tokens_nonreasoning": float(tok_off) if tok_off else None,
            }
        )

    # How concentrated is failure?
    solved_by_all = int(np.sum(np.all(scores >= 0.999, axis=1)))
    missed_by_all = int(np.sum(np.all(scores <= 0.001, axis=1)))
    item_mean = scores.mean(axis=1)
    per_bench_hard = {}
    for bench in benchmarks:
        sel = bench_of == bench
        per_bench_hard[bench] = {
            "n": int(sel.sum()),
            "missed_by_all": int(np.sum(np.all(scores[sel] <= 0.001, axis=1))),
            "solved_by_all": int(np.sum(np.all(scores[sel] >= 0.999, axis=1))),
            "mean_accuracy": float(scores[sel].mean()),
        }
        row = per_bench_hard[bench]
        row["share_missed_by_all"] = row["missed_by_all"] / row["n"]
        row["share_solved_by_all"] = row["solved_by_all"] / row["n"]

    # Rank selection, then the final factorization.
    ranks = list(range(1, 9))
    rank_scan = pick_rank(errors, ranks)
    best = min(rank_scan, key=lambda r: r["holdout_rmse"])["rank"]
    model = NMF(n_components=best, init="nndsvda", max_iter=4000, random_state=0)
    W = model.fit_transform(errors)
    H = model.components_
    recon = W @ H
    total_var = float(np.sum((errors - errors.mean()) ** 2))
    resid = float(np.sum((errors - recon) ** 2))
    explained = 1.0 - resid / total_var

    signatures = []
    for k in range(best):
        weight = W[:, k]
        per_bench = {}
        for bench in benchmarks:
            sel = bench_of == bench
            per_bench[bench] = float(np.mean(weight[sel]))
        loadings = {variants[j]: float(H[k, j]) for j in range(len(variants))}
        share = float(np.sum(weight[:, None] * H[k][None, :]) / max(np.sum(recon), 1e-9))
        signatures.append(
            {
                "signature": k + 1,
                "share_of_reconstructed_error": share,
                "mean_item_weight_by_benchmark": per_bench,
                "top_benchmarks": sorted(per_bench, key=per_bench.get, reverse=True)[:3],
                "variant_loadings": loadings,
                "top_variants": sorted(loadings, key=loadings.get, reverse=True)[:3],
                "bottom_variants": sorted(loadings, key=loadings.get)[:3],
            }
        )

    # How each run's errors split across the signatures, and whether that split
    # tracks reasoning mode rather than family or size.
    sig_share = {}
    for j, variant in enumerate(variants):
        col = np.maximum(H[:, j], 0.0)
        sig_share[variant] = (col / (col.sum() or 1.0)).tolist()
    reasoning_like = [v for v in variants if v.endswith("-reasoning") or v in ("DeepSeek-R1-0528", "Hermes-4.3-36B")]
    other = [v for v in variants if v not in reasoning_like]
    mode_split = {
        "reasoning_runs": reasoning_like,
        "other_runs": other,
        "mean_signature1_share_reasoning": float(np.mean([sig_share[v][0] for v in reasoning_like])),
        "mean_signature1_share_other": float(np.mean([sig_share[v][0] for v in other])),
        "min_signature1_share_reasoning": float(min(sig_share[v][0] for v in reasoning_like)),
        "max_signature1_share_other": float(max(sig_share[v][0] for v in other)),
    }

    fetch_log_path = os.path.join(RAW, "_fetch_log.json")
    fetch_log = {}
    if os.path.exists(fetch_log_path):
        with open(fetch_log_path, encoding="utf-8") as handle:
            fetch_log = json.load(handle)
    bytes_pulled = sum(r["bytes_pulled"] for r in records.values())
    bytes_full = sum(r.get("bytes_full_file", 0) for r in records.values())

    summary = {
        "n_variants": len(variants),
        "variants": variants,
        "benchmarks": benchmarks,
        "n_shared_questions": len(keys),
        "questions_per_benchmark": {b: int(np.sum(bench_of == b)) for b in benchmarks},
        "solved_by_all_variants": solved_by_all,
        "missed_by_all_variants": missed_by_all,
        "share_missed_by_all": missed_by_all / len(keys),
        "share_solved_by_all": solved_by_all / len(keys),
        "by_benchmark": per_bench_hard,
        "mean_item_accuracy": float(item_mean.mean()),
        "accuracy": accs,
        "mean_output_tokens": tokens,
        "reasoning_pairs": pairs_out,
        "nmf": {
            "rank_scan": rank_scan,
            "chosen_rank": best,
            "variance_explained": explained,
            "signatures": signatures,
            "signature_share_by_variant": sig_share,
            "mode_split": mode_split,
        },
        "download": {
            "bytes_pulled": bytes_pulled,
            "bytes_if_whole_files": bytes_full,
            "fraction_pulled": (bytes_pulled / bytes_full) if bytes_full else None,
            "files_read": len(records),
            "fetch_log_total": fetch_log.get("total_bytes_pulled"),
        },
    }

    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)

    with open(os.path.join(RESULTS, "item_matrix.csv"), "w", encoding="utf-8", newline="") as handle:
        handle.write("benchmark,item," + ",".join(variants) + "\n")
        for (bench, item), row in zip(keys, scores):
            handle.write("%s,%s,%s\n" % (bench, item, ",".join("%.4f" % v for v in row)))

    with open(os.path.join(RESULTS, "signature_weights.csv"), "w", encoding="utf-8", newline="") as handle:
        handle.write("benchmark,item," + ",".join("sig%d" % (k + 1) for k in range(best)) + "\n")
        for (bench, item), row in zip(keys, W):
            handle.write("%s,%s,%s\n" % (bench, item, ",".join("%.5f" % v for v in row)))

    print("variants: %d  benchmarks: %d  shared questions: %d" % (len(variants), len(benchmarks), len(keys)))
    print("missed by every variant: %d (%.1f%%)" % (missed_by_all, 100 * missed_by_all / len(keys)))
    print("solved by every variant: %d (%.1f%%)" % (solved_by_all, 100 * solved_by_all / len(keys)))
    print("NMF rank %d, variance explained %.3f" % (best, explained))
    for sig in signatures:
        print("  sig%d %.0f%% of error, top benchmarks %s" % (sig["signature"], 100 * sig["share_of_reconstructed_error"], sig["top_benchmarks"]))
    for pair in pairs_out:
        print("  %-16s reasoning delta %+.3f (helped %d / hurt %d benchmarks)" % (pair["family"], pair["delta_overall"], pair["benchmarks_helped"], pair["benchmarks_hurt"]))
    print("pulled %.1f MB of %.1f MB" % (bytes_pulled / 1e6, bytes_full / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
