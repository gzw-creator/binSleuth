import argparse
import collections
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb


METRICS = ("F1", "BLEU", "ROUGE-L", "VarCLR")
HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / "res" / "RQ4"


def shade_color(base_color, level):
    """Blend a model color with white."""
    base = np.asarray(to_rgb(base_color))
    return to_hex(1.0 - level * (1.0 - base))


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 6.4,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.0,
        "hatch.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def load_results_from_dir(input_dir):
    """Aggregate precomputed evaluation metrics from JSONL files."""
    data_dir = Path(input_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Input directory {data_dir} does not exist.")
    results = {}
    for path in sorted(data_dir.glob("*.jsonl")):
        name = path.stem.removesuffix("_light")
        parts = name.rsplit("-", 2)
        if len(parts) == 3 and parts[1] in ("NoCtx", "CtxZip") and parts[2] in ("ZeroShot", "FewShot"):
            key = tuple(parts)
        else:
            key = (name, "", "")
        if key in results:
            raise ValueError(f"Duplicate series: {name}")
        stats = collections.defaultdict(lambda: collections.defaultdict(float))
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    arch = row["arch"]
                    if not isinstance(arch, str) or not arch:
                        raise ValueError("arch must be a nonempty string")
                    values = {field: float(row[field]) for field in
                              ("tp", "fp", "fn", "varclr")}
                    rouge_key = "rouge-l" if "rouge-l" in row else "rouge_l"
                    values["rouge-l"] = float(row[rouge_key])
                    if row["bleu"] is not None:
                        values["bleu"] = float(row["bleu"])
                    if not all(math.isfinite(value) for value in values.values()):
                        raise ValueError("measurements must be finite")
                    if any(values[field] < 0 or not values[field].is_integer()
                           for field in ("tp", "fp", "fn")):
                        raise ValueError("TP/FP/FN must be nonnegative integers")
                    totals = stats[arch]
                    for field, value in values.items():
                        totals[field] += value
                    totals["count"] += 1
                    totals["bleu_count"] += "bleu" in values
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if not stats:
            raise ValueError(f"No measurements in {path}")
        results[key] = _finalize_stats(stats)
    if not results:
        raise ValueError(f"No JSONL input files found in {data_dir}.")
    return results


def _finalize_stats(stats):
    out = {}
    for arch, totals in stats.items():
        denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
        out[arch] = {
            "F1": 2 * totals["tp"] / denominator if denominator else 0.0,
            "BLEU": totals["bleu"] / totals["bleu_count"] if totals["bleu_count"] else np.nan,
            "ROUGE-L": totals["rouge-l"] / totals["count"],
            "VarCLR": totals["varclr"] / totals["count"],
        }
    return out


def print_table(results, series, architectures):
    headers = ("Arch", "Method", *METRICS)
    rows = []
    for arch in architectures:
        for key in series:
            method = "-".join(part for part in key if part)
            metrics = results[key].get(arch, {})
            row = [arch, method]
            for metric in METRICS:
                val = metrics.get(metric, np.nan)
                row.append(f"{val:.4f}" if math.isfinite(val) else "NaN")
            rows.append(row)
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    def fmt(values):
        return " | ".join(v.ljust(w) if i < 2 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths)))
    sep = "-+-".join("-" * w for w in widths)
    print(fmt(headers))
    prev_arch = None
    for row in rows:
        if row[0] != prev_arch:
            print(sep)
            prev_arch = row[0]
        print(fmt(row))


def draw(output_path=None, input_dir=DEFAULT_INPUT):
    output_path = Path(output_path) if output_path else Path(__file__).with_name("general_llm_mult_arch.pdf")
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("Output file must use the .pdf extension.")
    results = load_results_from_dir(input_dir)
    architectures = sorted({arch for values in results.values() for arch in values})
    # Match the reference figure's left-to-right model order.
    model_order = {"Qwen-3.5": 0, "DeepSeek-v4": 1,
                   "GPT-5.4": 2, "BinSleuth": 3}
    models = sorted({key[0] for key in results},
                    key=lambda model: (model_order.get(model, len(model_order)), model))
    settings = {"NoCtx": 0, "CtxZip": 1, "": 2}
    shots = {"ZeroShot": 0, "FewShot": 1, "": 2}
    series = sorted(results, key=lambda key: (models.index(key[0]), settings[key[1]], shots[key[2]]))
    colors = dict(zip(models, ("#2F7F7A", "#8E5EA2", "#B87533", "#245B8C")))
    palette = plt.get_cmap("tab10")
    for index, model in enumerate(models):
        colors.setdefault(model, to_hex(palette(index % palette.N)))
    configure_matplotlib()
    columns = min(2, len(architectures))
    rows = math.ceil(len(architectures) / columns)
    legend_rows = math.ceil(len(series) / 4)
    legend_height = 0.24 * legend_rows + 0.2
    height = 2.25 * rows + legend_height
    fig, axes = plt.subplots(rows, columns, figsize=(7.4, height),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.12,
                        top=1 - legend_height / height, wspace=0.10, hspace=0.25)
    x_values = np.arange(len(METRICS))
    bar_width = 0.8 / len(series)
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * bar_width
    maximum = max(value for data in results.values() for metrics in data.values()
                  for value in metrics.values() if math.isfinite(value))
    handles, labels = [], []
    for panel, (ax, arch) in enumerate(zip(axes.flat, architectures)):
        for index, key in enumerate(series):
            model, setting, shot = key
            metrics = results[key].get(arch, {})
            values = [metrics.get(metric, np.nan) for metric in METRICS]
            level = (0.62 if shot == "ZeroShot" else 0.78) if setting == "NoCtx" else (0.90 if shot == "ZeroShot" else 1.0)
            bars = ax.bar(x_values + offsets[index], values, width=bar_width * 0.92,
                          color=shade_color(colors[model], level), edgecolor=colors[model],
                          linewidth=0.55, hatch={"ZeroShot": "///", "FewShot": "\\\\", "": ""}[shot], zorder=3)
            if panel == 0:
                handles.append(bars[0])
                labels.append("-".join(part for part in key if part))
        ax.set_title(arch, pad=3)
        ax.set_ylim(0, maximum * 1.12 if maximum else 1)
        ax.set_xticks(x_values, METRICS)
        ax.tick_params(labelbottom=True)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55, color="#CFCFCF")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if panel % columns == 0:
            ax.set_ylabel("Score")
    for ax in list(axes.flat)[len(architectures):]:
        ax.set_visible(False)
    legend = fig.legend(handles, labels, loc="upper center", ncol=min(4, len(series)),
                        frameon=True, fancybox=False, framealpha=0.96,
                        borderpad=0.35, handlelength=1.7, handletextpad=0.45,
                        columnspacing=0.8, labelspacing=0.45, bbox_to_anchor=(0.5, 0.995))
    legend.get_frame().set_linewidth(0.5)
    legend.get_frame().set_edgecolor("#BDBDBD")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)
    print(f"Saved {output_path}")
    print_table(results, series, architectures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read precomputed JSONL measurements from RQs/res/RQ4 and generate a PDF plot.")
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_INPUT,
                        help="Scored JSONL directory. Default: RQs/res/RQ4")
    parser.add_argument("-o", "--output", type=Path, help="Output PDF path (default: next to this script).")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".pdf":
        parser.error("Output file must use the .pdf extension.")
    draw(args.output, args.input_dir)
