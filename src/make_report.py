"""Build site/index.html from results/summary.json. No build step, no CDN."""
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
SITE = os.path.join(ROOT, "site")

BLUE = "var(--series-1)"
ORANGE = "var(--series-2)"

PRETTY = {
    "aime24": "AIME 2024",
    "aime25": "AIME 2025",
    "bbh_generative": "BBH",
    "drop_generative_nous": "DROP",
    "gpqa_diamond": "GPQA Diamond",
    "ifeval": "IFEval",
    "math_500": "MATH-500",
    "mmlu_pro": "MMLU-Pro",
    "musr_generative": "MuSR",
    "obqa_generative": "OpenBookQA",
    "simpleqa_nous": "SimpleQA",
}


def esc(text):
    return html.escape(str(text), quote=True)


def pct(x, digits=1):
    return ("%." + str(digits) + "f%%") % (100 * x)


def tile(value, label, note=""):
    return (
        '<div class="tile"><div class="tile-v">%s</div><div class="tile-l">%s</div>'
        '<div class="tile-n">%s</div></div>' % (esc(value), esc(label), esc(note))
    )


def dumbbell(pairs, accs):
    """Non-reasoning vs reasoning macro accuracy, one row per model family."""
    rows = []
    for pair in pairs:
        rows.append(
            (
                pair["family"],
                accs[pair["nonreasoning"]]["_macro"],
                accs[pair["reasoning"]]["_macro"],
            )
        )
    rows.sort(key=lambda r: r[2], reverse=True)

    left, right, top = 132, 26, 14
    row_h, h_pad = 34, 18
    width = 680
    height = top + row_h * len(rows) + 44
    plot_w = width - left - right
    lo, hi = 0.0, max(max(r[1], r[2]) for r in rows) * 1.12

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Average accuracy with and without reasoning mode, by model family" class="chart" style="max-width:%dpx;min-width:%dpx">' % (width, height, width, min(width, 560))]
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        v = lo + frac * (hi - lo)
        gx = x(v)
        out.append('<line class="grid" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/>' % (gx, top, gx, top + row_h * len(rows)))
        out.append('<text class="ax" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (gx, top + row_h * len(rows) + 18, pct(v, 0)))
    for i, (name, off, on) in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        out.append('<text class="rowlab" x="%d" y="%.1f">%s</text>' % (left - 10, cy + 4, esc(name)))
        out.append('<line class="conn" x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (x(min(off, on)), cy, x(max(off, on)), cy))
        for value, color, label in ((off, ORANGE, "without reasoning"), (on, BLUE, "with reasoning")):
            out.append(
                '<circle class="dot" cx="%.1f" cy="%.1f" r="6.5" fill="%s"><title>%s, %s: %s</title></circle>'
                % (x(value), cy, color, esc(name), label, pct(value))
            )
        delta = on - off
        out.append(
            '<text class="delta %s" x="%.1f" y="%.1f">%+.1f pts</text>'
            % ("up" if delta >= 0 else "down", x(max(off, on)) + 12, cy + 4, 100 * delta)
        )
    out.append("</svg>")
    return "\n".join(out)


def heatmap(pairs, benchmarks):
    """Diverging heatmap of reasoning-mode gain, family x benchmark."""
    fams = [p["family"] for p in pairs]
    vals = [[p["delta_by_benchmark"][b] for b in benchmarks] for p in pairs]
    vmax = max(abs(v) for row in vals for v in row) or 1.0

    left, top = 132, 92
    cell_w, cell_h, gap = 46, 30, 2
    width = left + cell_w * len(benchmarks) + 20
    height = top + cell_h * len(fams) + 16

    def color(v):
        t = min(1.0, abs(v) / vmax)
        if abs(v) < 1e-9:
            return "var(--mid)"
        base = "var(--pos-%d)" if v > 0 else "var(--neg-%d)"
        step = 1 if t < 0.34 else (2 if t < 0.67 else 3)
        return base % step

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Change in accuracy from reasoning mode, by model family and benchmark" class="chart" style="max-width:%dpx;min-width:%dpx">' % (width, height, width, min(width, 560))]
    for j, bench in enumerate(benchmarks):
        cx = left + cell_w * j + cell_w / 2
        out.append('<text class="ax rot" transform="translate(%.1f,%d) rotate(-45)">%s</text>' % (cx, top - 8, esc(PRETTY.get(bench, bench))))
    for i, fam in enumerate(fams):
        cy = top + cell_h * i
        out.append('<text class="rowlab" x="%d" y="%.1f">%s</text>' % (left - 10, cy + cell_h / 2 + 4, esc(fam)))
        for j, bench in enumerate(benchmarks):
            v = vals[i][j]
            out.append(
                '<rect x="%.1f" y="%.1f" width="%d" height="%d" rx="3" fill="%s"><title>%s on %s: %+.1f pts</title></rect>'
                % (left + cell_w * j + gap / 2, cy + gap / 2, cell_w - gap, cell_h - gap, color(v), esc(fam), esc(PRETTY.get(bench, bench)), 100 * v)
            )
            out.append(
                '<text class="cell %s" x="%.1f" y="%.1f" text-anchor="middle">%s</text>'
                % ("on-strong" if abs(v) / vmax > 0.67 else "on-soft", left + cell_w * j + cell_w / 2, cy + cell_h / 2 + 4, ("%+.0f" % (100 * v)) if abs(round(100 * v)) >= 1 else "0")
            )
    out.append("</svg>")
    return "\n".join(out)


def rank_line(scan, chosen):
    width, height = 560, 240
    left, right, top, bottom = 58, 22, 16, 40
    xs = [r["rank"] for r in scan]
    ys = [r["holdout_rmse"] for r in scan]
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    lo, hi = lo - span * 0.18, hi + span * 0.12

    def X(r):
        return left + (width - left - right) * (r - xs[0]) / max(xs[-1] - xs[0], 1)

    def Y(v):
        return top + (height - top - bottom) * (hi - v) / (hi - lo)

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Held-out reconstruction error against the number of signatures" class="chart" style="max-width:%dpx;min-width:%dpx">' % (width, height, width, min(width, 560))]
    for k in range(4):
        v = lo + (hi - lo) * k / 3
        out.append('<line class="grid" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/>' % (left, Y(v), width - right, Y(v)))
        out.append('<text class="ax" x="%d" y="%.1f" text-anchor="end">%.3f</text>' % (left - 8, Y(v) + 4, v))
    out.append('<polyline class="series" points="%s"/>' % " ".join("%.1f,%.1f" % (X(r), Y(v)) for r, v in zip(xs, ys)))
    for r, v in zip(xs, ys):
        cls = "pt best" if r == chosen else "pt"
        out.append('<circle class="%s" cx="%.1f" cy="%.1f" r="%d"><title>%d signatures: held-out RMSE %.4f</title></circle>' % (cls, X(r), Y(v), 6 if r == chosen else 4, r, v))
        out.append('<text class="ax" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (X(r), height - 16, r))
    out.append('<text class="pick" x="%.1f" y="%.1f" text-anchor="middle">chosen: %d</text>' % (X(chosen), Y(ys[xs.index(chosen)]) - 14, chosen))
    out.append('<text class="axtitle" x="%d" y="%d">signatures</text>' % (width - right, height - 2))
    out.append("</svg>")
    return "\n".join(out)


def signature_bars(signatures, variants):
    """One stacked bar per variant: how its errors split across the signatures."""
    k = len(signatures)
    shares = []
    for v in variants:
        raw = [max(0.0, s["variant_loadings"][v]) for s in signatures]
        total = sum(raw) or 1.0
        shares.append([x / total for x in raw])

    order = sorted(range(len(variants)), key=lambda i: shares[i][0], reverse=True)
    left, top = 232, 10
    bar_h, row_h = 18, 26
    width = 700
    plot_w = width - left - 56
    height = top + row_h * len(variants) + 10

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Share of each model run\'s errors explained by each signature" class="chart" style="max-width:%dpx;min-width:%dpx">' % (width, height, width, min(width, 560))]
    for n, i in enumerate(order):
        y = top + row_h * n
        out.append('<text class="rowlab small" x="%d" y="%.1f">%s</text>' % (left - 10, y + bar_h / 2 + 4, esc(variants[i])))
        x0 = left
        for j, frac in enumerate(shares[i]):
            w = plot_w * frac
            if w > 0.4:
                out.append(
                    '<rect x="%.1f" y="%.1f" width="%.1f" height="%d" rx="%d" fill="var(--series-%d)"><title>%s, signature %d: %s of its errors</title></rect>'
                    % (x0, y, max(w - 2, 0.6), bar_h, 3 if (j == 0 or j == len(shares[i]) - 1) else 0, j + 1, esc(variants[i]), j + 1, pct(frac, 0))
                )
            x0 += w
        out.append('<text class="val" x="%.1f" y="%.1f">%s</text>' % (left + plot_w + 8, y + bar_h / 2 + 4, pct(shares[i][0], 0)))
    out.append("</svg>")
    return "\n".join(out)


def hardness_bars(by_bench):
    """Share of questions that every single run got wrong, per benchmark."""
    rows = sorted(by_bench.items(), key=lambda kv: kv[1]["share_missed_by_all"], reverse=True)
    left, right, top = 132, 118, 10
    row_h, bar_h = 28, 17
    width = 660
    plot_w = width - left - right
    height = top + row_h * len(rows) + 8
    hi = max(r[1]["share_missed_by_all"] for r in rows) or 1.0

    out = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Share of questions missed by every run, by benchmark" class="chart" style="max-width:%dpx;min-width:%dpx">' % (width, height, width, min(width, 560))]
    for i, (bench, row) in enumerate(rows):
        y = top + row_h * i
        out.append('<text class="rowlab" x="%d" y="%.1f">%s</text>' % (left - 10, y + bar_h / 2 + 4, esc(PRETTY.get(bench, bench))))
        w = plot_w * row["share_missed_by_all"] / hi
        out.append(
            '<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="4" fill="var(--series-1)"><title>%s: %d of %d questions missed by all runs</title></rect>'
            % (left, y, max(w, 1.0), bar_h, esc(PRETTY.get(bench, bench)), row["missed_by_all"], row["n"])
        )
        out.append('<text class="val" x="%.1f" y="%.1f">%s of %s</text>' % (left + w + 8, y + bar_h / 2 + 4, pct(row["share_missed_by_all"], 1), "{:,}".format(row["n"])))
    out.append("</svg>")
    return "\n".join(out)


def legend(items):
    parts = []
    for color, label in items:
        parts.append('<span class="lg"><span class="sw" style="background:%s"></span>%s</span>' % (color, esc(label)))
    return '<div class="legend">%s</div>' % "".join(parts)


def accuracy_table(summary):
    benches = summary["benchmarks"]
    head = "".join("<th>%s</th>" % esc(PRETTY.get(b, b)) for b in benches)
    rows = []
    for variant in sorted(summary["accuracy"], key=lambda v: -summary["accuracy"][v]["_macro"]):
        cells = "".join("<td>%s</td>" % pct(summary["accuracy"][variant][b], 1) for b in benches)
        rows.append("<tr><th scope=\"row\">%s</th><td class=\"macro\">%s</td>%s</tr>" % (esc(variant), pct(summary["accuracy"][variant]["_macro"], 1), cells))
    return (
        '<table><caption>pass@1 per benchmark, from the published per-question scores</caption>'
        '<thead><tr><th scope="col">Model run</th><th scope="col">Average</th>%s</tr></thead><tbody>%s</tbody></table>'
        % (head, "".join(rows))
    )


def build(summary):
    nmf = summary["nmf"]
    pairs = summary["reasoning_pairs"]
    benches = summary["benchmarks"]
    dl = summary["download"]
    sig_colors = [("var(--series-%d)" % (i + 1), "signature %d" % (i + 1)) for i in range(nmf["chosen_rank"])]

    hurt = [p for p in pairs if p["delta_overall"] < 0]
    helped_counts = [p["benchmarks_helped"] for p in pairs]
    mean_gain = sum(p["delta_overall"] for p in pairs) / len(pairs)
    tok_ratio = []
    for p in pairs:
        if p["mean_output_tokens_reasoning"] and p["mean_output_tokens_nonreasoning"]:
            tok_ratio.append(p["mean_output_tokens_reasoning"] / p["mean_output_tokens_nonreasoning"])
    tok_ratio = sum(tok_ratio) / len(tok_ratio) if tok_ratio else None

    top_sig = nmf["signatures"][0]

    tiles = "".join(
        [
            tile("{:,}".format(summary["n_shared_questions"]), "questions compared", "shared by all %d runs" % summary["n_variants"]),
            tile("%d" % summary["n_variants"], "published eval runs", "%d benchmarks each" % len(benches)),
            tile(pct(summary["share_missed_by_all"]), "missed by every run", "no run scored above zero"),
            tile("%.1f MB" % (dl["bytes_pulled"] / 1e6), "downloaded", "of %.0f MB on the server" % (dl["bytes_if_whole_files"] / 1e6)),
        ]
    )

    sig_items = []
    for sig in nmf["signatures"]:
        tops = ", ".join(PRETTY.get(b, b) for b in sig["top_benchmarks"])
        sig_items.append(
            "<li><span class=\"sw\" style=\"background:var(--series-%d)\"></span><b>Signature %d</b> &mdash; %s of the reconstructed error. Heaviest on %s. Loads most on %s."
            "</li>" % (sig["signature"], sig["signature"], pct(sig["share_of_reconstructed_error"], 0), esc(tops), esc(", ".join(sig["top_variants"][:2])))
        )

    ifeval_losses = [p for p in pairs if p["delta_by_benchmark"].get("ifeval", 0) < 0]
    worst = min(pairs, key=lambda p: p["delta_by_benchmark"].get("ifeval", 0))
    gains = sorted(100 * p["delta_overall"] for p in pairs)
    headline = (
        "Reasoning mode buys accuracy and sells instruction-following. It is worth %+.1f to %+.1f points on average, "
        "yet %d of the %d families get worse at IFEval with it on \u2014 %s by %.0f points."
        % (gains[0], gains[-1], len(ifeval_losses), len(pairs), worst["family"], -100 * worst["delta_by_benchmark"]["ifeval"])
    )

    doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>evalsig &mdash; error signatures across public eval runs</title>
<style>
:root {{ color-scheme: light dark; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--page); color: var(--text-primary);
  font: 16px/1.6 ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-text-size-adjust: 100%;
}}
.viz-root {{
  --page: #fbfbfa; --surface-1: #ffffff; --line: #e6e6e3;
  --text-primary: #191919; --text-secondary: #666666;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
  --mid: #efefef;
  --pos-1: #cce3fd; --pos-2: #6aabf1; --pos-3: #2370cd;
  --neg-1: #fbdcdc; --neg-2: #f08f8f; --neg-3: #d32f2f;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    --page: #131313; --surface-1: #1b1b1b; --line: #303030;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
    --mid: #383838;
    --pos-1: #16325a; --pos-2: #1b64be; --pos-3: #519ced;
    --neg-1: #4a1f1f; --neg-2: #a33a3a; --neg-3: #eb6263;
  }}
}}
.wrap {{ max-width: 920px; margin: 0 auto; padding: 40px 20px 72px; }}
header p.kicker {{ color: var(--text-secondary); margin: 0 0 6px; font-size: 14px; letter-spacing: .06em; text-transform: uppercase; }}
h1 {{ font-size: 30px; line-height: 1.2; margin: 0 0 10px; letter-spacing: -0.01em; }}
h2 {{ font-size: 19px; margin: 44px 0 6px; letter-spacing: -0.01em; }}
h3 {{ font-size: 15px; margin: 0 0 4px; color: var(--text-secondary); font-weight: 600; }}
p {{ margin: 0 0 12px; }}
p.lede {{ font-size: 18px; color: var(--text-primary); }}
p.sub {{ color: var(--text-secondary); font-size: 14.5px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 22px 0 8px; }}
.tile {{ background: var(--surface-1); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
.tile-v {{ font-size: 26px; font-weight: 650; letter-spacing: -0.02em; }}
.tile-l {{ font-size: 13.5px; margin-top: 2px; }}
.tile-n {{ font-size: 12.5px; color: var(--text-secondary); margin-top: 2px; }}
.card {{ background: var(--surface-1); border: 1px solid var(--line); border-radius: 10px; padding: 16px 16px 10px; margin: 14px 0 0; overflow-x: auto; }}
.chart {{ display: block; width: 100%; height: auto; }}
.grid {{ stroke: var(--line); stroke-width: 1; }}
.ax {{ fill: var(--text-secondary); font-size: 11px; }}
.axtitle {{ fill: var(--text-secondary); font-size: 11px; text-anchor: end; }}
.rot {{ fill: var(--text-secondary); font-size: 11px; text-anchor: start; }}
.rowlab {{ fill: var(--text-primary); font-size: 12.5px; text-anchor: end; }}
.rowlab.small {{ font-size: 11.5px; }}
.conn {{ stroke: var(--line); stroke-width: 3; }}
.dot {{ stroke: var(--surface-1); stroke-width: 2; }}
.delta {{ font-size: 11.5px; fill: var(--text-secondary); }}
.cell {{ font-size: 10.5px; }}
.cell.on-strong {{ fill: #ffffff; }}
.cell.on-soft {{ fill: var(--text-primary); }}
.series {{ fill: none; stroke: var(--series-1); stroke-width: 2; }}
.pt {{ fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }}
.pt.best {{ fill: var(--series-2); }}
.pick {{ font-size: 11px; fill: var(--series-2); }}
.val {{ font-size: 11.5px; fill: var(--text-secondary); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 10px 2px 2px; font-size: 12.5px; color: var(--text-secondary); }}
.lg {{ display: inline-flex; align-items: center; gap: 6px; }}
.sw {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; }}
ul.sigs {{ list-style: none; padding: 0; margin: 10px 0 0; }}
ul.sigs li {{ margin: 0 0 8px; font-size: 14.5px; }}
ul.sigs .sw {{ margin-right: 7px; }}
table {{ border-collapse: collapse; font-size: 12.5px; width: 100%; min-width: 760px; }}
caption {{ text-align: left; color: var(--text-secondary); font-size: 12.5px; padding-bottom: 8px; }}
th, td {{ text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
thead th {{ color: var(--text-secondary); font-weight: 600; }}
tbody th {{ text-align: left; font-weight: 500; }}
td.macro {{ font-weight: 650; }}
.note {{ font-size: 13px; color: var(--text-secondary); border-left: 2px solid var(--line); padding-left: 12px; margin-top: 14px; }}
footer {{ margin-top: 48px; color: var(--text-secondary); font-size: 13px; border-top: 1px solid var(--line); padding-top: 14px; }}
code {{ font-size: 12.5px; background: var(--surface-1); border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px; }}
@media (max-width: 640px) {{ h1 {{ font-size: 25px; }} .wrap {{ padding: 28px 14px 56px; }} }}
</style>
</head>
<body class="viz-root">
<div class="wrap">
<header>
  <p class="kicker">evalsig</p>
  <h1>What {n_runs} public evaluation runs disagree about</h1>
  <p class="lede">{headline}</p>
  <p class="sub">Built from the per-question scores Nous Research publishes in its <code>eval-*</code> datasets on Hugging Face. {n_items} questions across {n_bench} benchmarks, every one of them scored by all {n_runs} runs. Nothing here was re-generated or re-graded: these are the published numbers, re-cut question by question.</p>
</header>

<div class="tiles">{tiles}</div>

<h2>Reasoning mode, family by family</h2>
<p class="sub">Average pass@1 over the shared questions, with and without reasoning mode, for the seven families published in both modes.</p>
<div class="card">{dumbbell}
{legend_modes}</div>

<h2>Where the gain actually comes from</h2>
<p class="sub">Change in pass@1 from turning reasoning on, in percentage points. Blue is a gain, red is a loss.</p>
<div class="card">{heatmap}
{legend_div}</div>
<p class="note">{token_note}</p>

<h2>The floor nothing clears</h2>
<p class="sub">{missed_line}</p>
<div class="card">{hardness}</div>

<h2>Error signatures</h2>
<p class="sub">The questions form a matrix: one row per question, one column per run, each cell the fraction of that run's samples that got it wrong. Factoring that matrix the way a mutation-count matrix gets factored pulls out a few shared failure patterns. The rank was picked by masking {holdout} of the cells, refitting, and scoring only the masked cells.</p>
<div class="card">{rankline}</div>
<p class="sub" style="margin-top:14px">{rank_sentence}</p>
<ul class="sigs">{sig_items}</ul>
<div class="card">{sigbars}
{legend_sigs}</div>
<p class="sub">Each bar is one run, split by which signature explains its errors. Sorted by the share on signature 1. {mode_line}</p>

<h2>Every number, as a table</h2>
<div class="card">{table}</div>

<h2>How it was run</h2>
<p class="sub">The eval dumps are about {full_mb:.0f} MB of Parquet in total, nearly all of it generated text. Parquet stores each column in its own byte range, so the fetcher asks for the footer and then only the columns it needs &mdash; the question id, the metric struct, and the output-token count &mdash; over HTTP range requests. That came to <b>{pulled_mb:.1f} MB</b>, or {frac} of the bytes, and it is why this runs on a laptop with no GPU.</p>

<footer>
<p>Source data: the <code>NousResearch/eval-*</code> datasets on Hugging Face, read on {asof}. Scores are whatever the published <code>metric</code> field says; no model was run and no answer was re-graded here. Rank selection and the factorization ran on a Windows laptop, CPU only.</p>
<p>Charts are hand-written SVG; numbers come from <code>results/summary.json</code> in the repository.</p>
</footer>
</div>
</body>
</html>
"""
    token_note = "Reasoning runs emit about %.1fx the output tokens of their non-reasoning twins, averaged over the benchmarks where the published dumps record a token count." % tok_ratio if tok_ratio else "The published dumps did not carry a usable output-token count for every run, so no token comparison is shown."

    rank_sentence = (
        "Held-out error bottoms out at %d signatures, and those %d together account for %s of the variance in the error matrix. "
        "Signature 1 alone carries %s of the reconstructed error."
        % (nmf["chosen_rank"], nmf["chosen_rank"], pct(nmf["variance_explained"], 0), pct(top_sig["share_of_reconstructed_error"], 0))
    )

    hardest = max(summary["by_benchmark"].items(), key=lambda kv: kv[1]["missed_by_all"])
    missed_line = (
        "%s of the %s shared questions \u2014 %s of them \u2014 were missed by all %d runs, and %s were solved by all of them. "
        "They are not spread evenly. %s alone holds %s of them, %s of its %s questions. "
        "The benchmarks scored over many samples per question sit at the other end: a run has to miss every sample to count, which almost never happens."
        % (
            pct(summary["share_missed_by_all"]),
            "{:,}".format(summary["n_shared_questions"]),
            "{:,}".format(summary["missed_by_all_variants"]),
            summary["n_variants"],
            pct(summary["share_solved_by_all"]),
            PRETTY.get(hardest[0], hardest[0]),
            pct(hardest[1]["missed_by_all"] / summary["missed_by_all_variants"], 0),
            pct(hardest[1]["share_missed_by_all"]),
            "{:,}".format(hardest[1]["n"]),
        )
    )

    ms = nmf.get("mode_split")
    if ms and nmf["chosen_rank"] >= 2:
        mode_line = (
            "The split lines up with reasoning mode, not with family or size: the %d reasoning-style runs average %s on signature 1 "
            "and the other %d average %s, and the two groups do not overlap \u2014 though only just, %s against %s at the boundary."
            % (
                len(ms["reasoning_runs"]),
                pct(ms["mean_signature1_share_reasoning"], 0),
                len(ms["other_runs"]),
                pct(ms["mean_signature1_share_other"], 0),
                pct(ms["max_signature1_share_other"], 1),
                pct(ms["min_signature1_share_reasoning"], 1),
            )
        )
    else:
        mode_line = ""

    import datetime

    return doc.format(
        n_runs=summary["n_variants"],
        n_items="{:,}".format(summary["n_shared_questions"]),
        n_bench=len(benches),
        headline=esc(headline),
        tiles=tiles,
        dumbbell=dumbbell(pairs, summary["accuracy"]),
        legend_modes=legend([(BLUE, "with reasoning"), (ORANGE, "without reasoning")]),
        heatmap=heatmap(pairs, benches),
        legend_div=legend([("var(--pos-3)", "reasoning helps"), ("var(--mid)", "no change"), ("var(--neg-3)", "reasoning hurts")]),
        token_note=token_note,
        hardness=hardness_bars(summary["by_benchmark"]),
        missed_line=esc(missed_line),
        holdout="10%",
        rankline=rank_line(nmf["rank_scan"], nmf["chosen_rank"]),
        rank_sentence=rank_sentence,
        sig_items="".join(sig_items),
        sigbars=signature_bars(nmf["signatures"], summary["variants"]),
        legend_sigs=legend(sig_colors),
        mode_line=esc(mode_line),
        table=accuracy_table(summary),
        full_mb=dl["bytes_if_whole_files"] / 1e6,
        pulled_mb=dl["bytes_pulled"] / 1e6,
        frac=pct(dl["fraction_pulled"], 1),
        asof=datetime.date.today().isoformat(),
    )


def main():
    with open(os.path.join(RESULTS, "summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    os.makedirs(SITE, exist_ok=True)
    out = os.path.join(SITE, "index.html")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(build(summary))
    print("wrote", out)


if __name__ == "__main__":
    main()
