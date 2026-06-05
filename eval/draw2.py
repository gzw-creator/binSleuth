from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent

SOURCE_MODELS = [
    "DeepSeek-v3.2",
    "GPT-5.4",
    "Claude",
    "DeepSeek-v4",
    "Qwen3.5",
    "BinSleuth",
]

MODELS = [
    # Existing Qwen3.5 and DeepSeek-v4 data columns were filled in reversed.
    # Keep the raw columns unchanged and map labels to the corrected source.
    {"label": "Qwen3.5", "source": "DeepSeek-v4"},
    {"label": "DeepSeek-v4", "source": "Qwen3.5"},
    {"label": "GPT-5.4", "source": "GPT-5.4"},
    {"label": "BinSleuth", "source": "BinSleuth"},
]

ARCHITECTURES = [
    "arm_32",
    "mips_32",
    "x86_32",
    "x86_64",
]

METRICS = ["F1", "BLEU", "ROUGE", "VarCLR"]
SETTINGS = ["NoCtx", "CtxZip"]

MODEL_STYLE = {
    "GPT-5.4": {"color": "#B87533", "marker": "s"},
    "DeepSeek-v4": {"color": "#8E5EA2", "marker": "D"},
    "Qwen3.5": {"color": "#2F7F7A", "marker": "o"},
    "BinSleuth": {"color": "#245B8C", "marker": "P"},
}

SETTING_STYLE = {
    "NoCtx": {"linestyle": "--", "alpha": 0.82},
    "CtxZip": {"linestyle": "-", "alpha": 1.0},
}

BAR_STYLE = {
    "NoCtx": {"alpha": 0.42, "hatch": "///"},
    "CtxZip": {"alpha": 0.84, "hatch": ""},
}


def derive_metric_values(f1_values):
    """Fallback values for metrics whose exact numbers have not been filled in."""
    f1 = np.asarray(f1_values, dtype=float)
    return {
        "F1": f1.tolist(),
        "BLEU": np.clip(f1 * 0.82, 0, 1).round(4).tolist(),
        "ROUGE": np.clip(f1 * 0.92, 0, 1).round(4).tolist(),
        "VarCLR": np.clip(0.54 + f1 * 0.26, 0, 1).round(4).tolist(),
    }


# Replace the fallback-derived BLEU/ROUGE/VarCLR arrays with exact values when
# available. Each array follows MODELS order.
F1_RESULTS = {
    "arm_32": {
        "NoCtx": [0.191, 0.295, 0.331, 0.272, 0.509],
        "CtxZip": [0.210, 0.315, 0.350, 0.290, 0.539],
    },
    "mips_32": {
        "NoCtx": [0.191, 0.295, 0.331, 0.272, 0.525],
        "CtxZip": [0.210, 0.315, 0.350, 0.290, 0.542],
    },
    "x86_32": {
        "NoCtx": [0.191, 0.295, 0.331, 0.272, 0.524],
        "CtxZip": [0.210, 0.315, 0.350, 0.290, 0.540],
    },
    "x86_64": {
        "NoCtx": [0.191, 0.295, 0.331, 0.272, 0.539],
        "CtxZip": [0.210, 0.315, 0.350, 0.290, 0.563],
    },
}

RESULTS = {
    arch: {
        setting: derive_metric_values(F1_RESULTS[arch][setting])
        for setting in SETTINGS
    }
    for arch in ARCHITECTURES
}

QWEN35_INDEX = SOURCE_MODELS.index("Qwen3.5")
BIN_SLEUTH_INDEX = SOURCE_MODELS.index("BinSleuth")
for arch in ARCHITECTURES:
    for setting in SETTINGS:
        for metric in METRICS:
            RESULTS[arch][setting][metric].append(
                RESULTS[arch][setting][metric][QWEN35_INDEX]
            )

BIN_SLEUTH_CTXZIP = {
    "arm_32": {
        "F1": 0.5094,
        "BLEU": 0.6120,
        "ROUGE": 0.4590,
        "VarCLR": 0.6994,
    },
    "mips_32": {
        "F1": 0.5389,
        "BLEU": 0.6265,
        "ROUGE": 0.4897,
        "VarCLR": 0.7149,
    },
    "x86_32": {
        "F1": 0.5239,
        "BLEU": 0.6238,
        "ROUGE": 0.4766,
        "VarCLR": 0.7127,
    },
    "x86_64": {
        "F1": 0.5628,
        "BLEU": 0.6494,
        "ROUGE": 0.5115,
        "VarCLR": 0.7302,
    },
}

for arch, metrics in BIN_SLEUTH_CTXZIP.items():
    for metric, value in metrics.items():
        RESULTS[arch]["CtxZip"][metric][BIN_SLEUTH_INDEX] = value

DEEPSEEK_V4_CTXZIP = {
    "arm_32": {
        "F1": 0.2718,
        "BLEU": 0.4504,
        "ROUGE": 0.2301,
        "VarCLR": 0.5481,
    },
    "mips_32": {
        "F1": 0.3127,
        "BLEU": 0.4658,
        "ROUGE": 0.2670,
        "VarCLR": 0.5696,
    },
    "x86_32": {
        "F1": 0.2729,
        "BLEU": 0.4585,
        "ROUGE": 0.2326,
        "VarCLR": 0.5496,
    },
    "x86_64": {
        "F1": 0.2709,
        "BLEU": 0.4507,
        "ROUGE": 0.2330,
        "VarCLR": 0.5490,
    },
}

DEEPSEEK_V4_INDEX = SOURCE_MODELS.index("DeepSeek-v4")
for arch, metrics in DEEPSEEK_V4_CTXZIP.items():
    for metric, value in metrics.items():
        RESULTS[arch]["CtxZip"][metric][DEEPSEEK_V4_INDEX] = value

DEEPSEEK_V4_NOCTX = {
    "arm_32": {
        "F1": 0.2666,
        "BLEU": 0.4495,
        "ROUGE": 0.2328,
        "VarCLR": 0.5454,
    },
    "mips_32": {
        "F1": 0.2830,
        "BLEU": 0.4657,
        "ROUGE": 0.2682,
        "VarCLR": 0.5630,
    },
    "x86_32": {
        "F1": 0.2730,
        "BLEU": 0.4559,
        "ROUGE": 0.2319,
        "VarCLR": 0.5391,
    },
    "x86_64": {
        "F1": 0.2694,
        "BLEU": 0.4566,
        "ROUGE": 0.2347,
        "VarCLR": 0.5442,
    },
}

for arch, metrics in DEEPSEEK_V4_NOCTX.items():
    for metric, value in metrics.items():
        RESULTS[arch]["NoCtx"][metric][DEEPSEEK_V4_INDEX] = value

GPT54_NOCTX = {
    "arm_32": {
        "F1": 0.3435,
        "BLEU": 0.4793,
        "ROUGE": 0.3068,
        "VarCLR": 0.6211,
    },
    "mips_32": {
        "F1": 0.3594,
        "BLEU": 0.4914,
        "ROUGE": 0.3194,
        "VarCLR": 0.6234,
    },
    "x86_32": {
        "F1": 0.3567,
        "BLEU": 0.4915,
        "ROUGE": 0.3184,
        "VarCLR": 0.6266,
    },
    "x86_64": {
        "F1": 0.3660,
        "BLEU": 0.4846,
        "ROUGE": 0.3340,
        "VarCLR": 0.6329,
    },
}

GPT54_CTXZIP = {
    "arm_32": {
        "F1": 0.3334,
        "BLEU": 0.4793,
        "ROUGE": 0.2948,
        "VarCLR": 0.6102,
    },
    "mips_32": {
        "F1": 0.3616,
        "BLEU": 0.4964,
        "ROUGE": 0.3226,
        "VarCLR": 0.6202,
    },
    "x86_32": {
        "F1": 0.3485,
        "BLEU": 0.4876,
        "ROUGE": 0.3094,
        "VarCLR": 0.6216,
    },
    "x86_64": {
        "F1": 0.3179,
        "BLEU": 0.4701,
        "ROUGE": 0.2947,
        "VarCLR": 0.6128,
    },
}

GPT54_INDEX = SOURCE_MODELS.index("GPT-5.4")
for arch, metrics in GPT54_NOCTX.items():
    for metric, value in metrics.items():
        RESULTS[arch]["NoCtx"][metric][GPT54_INDEX] = value

for arch, metrics in GPT54_CTXZIP.items():
    for metric, value in metrics.items():
        RESULTS[arch]["CtxZip"][metric][GPT54_INDEX] = value

QWEN35_NOCTX = {
    "arm_32": {
        "F1": 0.3202,
        "BLEU": 0.4615,
        "ROUGE": 0.2747,
        "VarCLR": 0.6020,
    },
    "mips_32": {
        "F1": 0.3486,
        "BLEU": 0.4867,
        "ROUGE": 0.3045,
        "VarCLR": 0.6076,
    },
    "x86_32": {
        "F1": 0.3297,
        "BLEU": 0.4709,
        "ROUGE": 0.2813,
        "VarCLR": 0.5989,
    },
    "x86_64": {
        "F1": 0.3317,
        "BLEU": 0.4680,
        "ROUGE": 0.2868,
        "VarCLR": 0.6104,
    },
}

QWEN35_CTXZIP = {
    "arm_32": {
        "F1": 0.2995,
        "BLEU": 0.4524,
        "ROUGE": 0.2576,
        "VarCLR": 0.5908,
    },
    "mips_32": {
        "F1": 0.3447,
        "BLEU": 0.4844,
        "ROUGE": 0.2969,
        "VarCLR": 0.6031,
    },
    "x86_32": {
        "F1": 0.3105,
        "BLEU": 0.4588,
        "ROUGE": 0.2651,
        "VarCLR": 0.5912,
    },
    "x86_64": {
        "F1": 0.3075,
        "BLEU": 0.4596,
        "ROUGE": 0.2630,
        "VarCLR": 0.5946,
    },
}

for arch, metrics in QWEN35_NOCTX.items():
    for metric, value in metrics.items():
        RESULTS[arch]["NoCtx"][metric][QWEN35_INDEX] = value

for arch, metrics in QWEN35_CTXZIP.items():
    for metric, value in metrics.items():
        RESULTS[arch]["CtxZip"][metric][QWEN35_INDEX] = value


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def draw():
    configure_matplotlib()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.4, 4.75),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.14, top=0.80, wspace=0.10, hspace=0.25)

    x_values = np.arange(len(METRICS))
    legend_handles = []
    legend_labels = []
    model_indices = [SOURCE_MODELS.index(model["source"]) for model in MODELS]

    series = []
    for model, model_index in zip(MODELS, model_indices):
        model_label = model["label"]
        settings = ["CtxZip"] if model_label == "BinSleuth" else SETTINGS
        for setting in settings:
            label = model_label if model_label == "BinSleuth" else f"{model_label}-{setting}"
            series.append((model_label, model_index, setting, label))

    bar_width = 0.105
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * bar_width

    for ax, arch in zip(axes.flatten(), ARCHITECTURES):
        for idx, (model_label, model_index, setting, label) in enumerate(series):
            model_style = MODEL_STYLE[model_label]
            bar_style = BAR_STYLE[setting]
            y_values = [
                RESULTS[arch][setting][metric][model_index]
                for metric in METRICS
            ]
            bars = ax.bar(
                x_values + offsets[idx],
                y_values,
                width=bar_width * 0.92,
                color=model_style["color"],
                edgecolor=model_style["color"],
                linewidth=0.55,
                alpha=bar_style["alpha"],
                hatch=bar_style["hatch"],
                label=label,
                zorder=3,
            )
            if ax is axes.flatten()[0]:
                legend_handles.append(bars[0])
                legend_labels.append(label)

        ax.set_title(arch.replace("_", "-"), pad=3)
        ax.set_ylim(0.0, 0.76)
        ax.set_yticks([0.20, 0.35, 0.50, 0.65])
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55, color="#CFCFCF")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[-1]:
        ax.set_xticks(x_values)
        ax.set_xticklabels(METRICS)

    axes[0, 0].set_ylabel("Score")
    axes[1, 0].set_ylabel("Score")

    legend = fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        borderpad=0.35,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.9,
        bbox_to_anchor=(0.5, 0.985),
    )
    legend.get_frame().set_linewidth(0.5)
    legend.get_frame().set_edgecolor("#BDBDBD")

    pdf_path = OUTPUT_DIR / "general_llm_mult_arch.pdf"
    png_path = OUTPUT_DIR / "general_llm_mult_arch.png"

    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    draw()
