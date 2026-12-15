# evalsig

Pulls apart the per-question scores inside public model-evaluation dumps, and factors the item-by-model error matrix into a few shared failure signatures.

## Why I built this

My research is in cancer genomics. A lot of it is the same shape: you get a big non-negative matrix (mutation counts by sample), you factor it into a handful of signatures, and the signatures turn out to mean something. When I saw that some labs publish their eval runs question by question instead of as a single leaderboard number, I realized that is the same shape too. One row per question, one column per model run, each cell how often that run got it wrong. So I tried factoring it and seeing what came out.

The other half was practical. The dumps are hundreds of megabytes of generated text, and I have a laptop with no real GPU. I did not want to download them.

## What it does

1. Reads the per-question `metric` field out of public `eval-*` datasets on Hugging Face, over HTTP range requests, so only the columns it needs come down the wire.
2. Lines the runs up on the questions they all answered.
3. Reports per-benchmark accuracy, and the paired difference between each model's reasoning and non-reasoning run.
4. Builds the error matrix and factors it with non-negative matrix factorization. The number of signatures is picked by masking 10% of the cells, refitting, and scoring only the masked cells.
5. Writes `results/summary.json` and a static report page in `site/`.

## Results

Everything below comes from `results/summary.json`, built on 2026-12-14 from 17 published evaluation runs over 11 benchmarks.

**The matrix.** 28,194 questions are scored by all 17 runs. 11.0% of them (3,111) are missed by every run; 31.6% are solved by every run. The misses are lopsided: SimpleQA holds 73% of them, 52.6% of its 4,321 questions. Benchmarks scored over many samples per question sit at the other end, because a run has to miss every sample to count.

**Reasoning mode buys accuracy and sells instruction-following.** Across the seven families published in both modes, turning reasoning on is worth between +1.9 and +14.8 points on average. But five of the seven get *worse* on IFEval, the instruction-following benchmark: Hermes-4-14B -4.1, Hermes-4-70B -5.9, Hermes-4-405B -9.6, Qwen3-14B -1.1, and Cogito-v2-70B -49.0 points. Three families also lose ground on BBH. That is the result I did not expect, and it is the one I would want checked first.

**The cost.** Reasoning runs emit about 14x the output tokens of their non-reasoning twins, on the benchmarks where the dumps record a token count. The ratio ranges from 3.9x to 22.5x by family.

**Two error signatures, and they are reasoning mode.** Held-out reconstruction picks 2 signatures, which together explain 70% of the variance in the error matrix. Signature 1 carries 62% of the reconstructed error. Splitting each run's errors between the two, the nine reasoning-style runs average 97.6% on signature 1 and the other eight average 42.0%, and the two groups do not overlap - 84.0% against 86.7% at the boundary. So the strongest structure in *which questions get missed* follows reasoning mode, not model family and not model size. Hermes-4.3-36B and DeepSeek-R1 sit with the reasoning group; DeepSeek-V3-0324 sits closest to the line from the other side.

**The fetch.** The 187 Parquet files hold 2,334 MB on the server. Reading only the columns needed, over HTTP range requests, pulled 145 MB - 6.2%. That is the whole reason this fits on a laptop.

A static report with the charts is in `site/index.html`.

## Limitations

- These are the publishers' own scores. I did not run a model, re-grade an answer, or check that the grading is right. If the published grader is wrong about a question, I am wrong about it too.
- Questions are matched on the document id inside each dump. If two runs number their questions differently on some benchmark, those questions drop out of the shared set rather than being mismatched, but I have not verified the ids against the original benchmark sources.
- "Reasoning" and "non-reasoning" mean whatever each published run meant by them. The runs also differ in sampling settings I cannot see.
- NMF signatures are a description, not a cause. Nothing here says *why* a group of questions is hard.
- Output-token counts come from a field in the dumps whose exact definition is not documented, so treat the token ratio as a rough scale, not a billing number.
- Not every benchmark in the dumps is covered. Three have no per-question config at all, one is missing for one run, and I left out a general MMLU split to keep the fetch small. Eleven benchmarks are used.
- Everything ran on a Windows laptop, CPU only. There is no GPU work in this project at all.

## How to run it

```
pip install -r requirements.txt
python src/fetch_metrics.py      # downloads only the needed columns into data/
python src/analyze.py            # writes results/
python src/make_report.py        # writes site/index.html
python -m pytest tests -q
```

`data/` is ignored by git. `results/` holds the numbers the report and this README quote.

## Data and privacy

Everything comes from public datasets on Hugging Face. No API key, no account, and no personal data. The fetcher only reads; it never writes anywhere remote.
