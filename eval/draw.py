from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent

MODEL_ORDER = ("CL", "DC", "QC")
MODEL_LABELS = {
    "CL": "CodeLlama",
    "DC": "DeepSeek-Coder",
    "QC": "Qwen-Coder",
}

CTX_ORDER = ("noctx", "normalctx", "compress_ctx")
CTX_LABELS = ("NoCtx", "NormalCtx", "CtxZip")
CTX_BAR_COLORS = ("#D8D8D8", "#BFBFBF", "#DCEAF7")

TOKEN_NORMAL = {
    "CL": 2667.50,
    "DC": 2624.70,
    "QC": 2320.83,
}

TOKEN_COMPRESS = {
    "CL": 1205.68,
    "DC": 1191.69,
    "QC": 1040.73,
}

DATA = {
    "ARM32": {
        "noctx": [0.4438, 0.4146, 0.4563],
        "normalctx": [0.440, 0.403, 0.504],
        "compress_ctx": [0.506, 0.446, 0.509],
    },
    "MIPS32": {
        "noctx": [0.4943, 0.4670, 0.4873],
        "normalctx": [0.479, 0.430, 0.525],
        "compress_ctx": [0.542, 0.482, 0.539],
    },
    "x86-32": {
        "noctx": [0.3665, 0.3698, 0.4405],
        "normalctx": [0.424, 0.403, 0.529],
        "compress_ctx": [0.496, 0.453, 0.524],
    },
    "x86-64": {
        "noctx": [0.5060, 0.4588, 0.5140],
        "normalctx": [0.459, 0.431, 0.557],
        "compress_ctx": [0.546, 0.498, 0.563],
    },
}

TOKEN_NOCTX = {
    "ARM32": [668.80, 659.28, 585.67],
    "MIPS32": [629.64, 619.47, 543.73],
    "x86-32": [645.19, 636.19, 557.48],
    "x86-64": [675.46, 665.38, 592.73],
}

ARCH_STYLE = {
    "ARM32": {"color": "#0072B2", "marker": "o"},
    "MIPS32": {"color": "#D55E00", "marker": "s"},
    "x86-32": {"color": "#009E73", "marker": "^"},
    "x86-64": {"color": "#CC79A7", "marker": "D"},
}


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def mean_tokens_for_model(model):
    model_index = MODEL_ORDER.index(model)
    noctx = np.mean([TOKEN_NOCTX[arch][model_index] for arch in DATA])
    return [noctx, TOKEN_NORMAL[model], TOKEN_COMPRESS[model]]


def draw_tradeoff():
    configure_matplotlib()

    fig, axes = plt.subplots(
        1,
        len(MODEL_ORDER),
        figsize=(6.9, 2.45),
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.40, top=0.72, wspace=0.08)

    legend_handles = []
    x_values = np.arange(len(CTX_ORDER))
    for ax, model in zip(axes, MODEL_ORDER):
        model_index = MODEL_ORDER.index(model)
        token_values = mean_tokens_for_model(model)

        token_ax = ax.twinx()
        token_ax.bar(
            x_values,
            token_values,
            width=0.46,
            color=CTX_BAR_COLORS,
            edgecolor="#C8C8C8",
            linewidth=0.35,
            alpha=0.50,
            zorder=0,
        )
        token_ax.set_ylim(0, 2900)
        token_ax.set_yticks([0, 1000, 2000])
        token_ax.tick_params(axis="y", labelsize=7, colors="#6A6A6A", width=0.6, length=2.5)
        token_ax.spines["top"].set_visible(False)
        token_ax.spines["left"].set_visible(False)
        token_ax.spines["right"].set_linewidth(0.6)
        token_ax.spines["right"].set_color("#9A9A9A")
        if ax is axes[-1]:
            token_ax.set_ylabel("Tokens", color="#555555", fontsize=8)
        else:
            token_ax.set_yticklabels([])

        ax.set_zorder(token_ax.get_zorder() + 1)
        ax.patch.set_visible(False)

        for arch, style in ARCH_STYLE.items():
            y_values = [DATA[arch][ctx][model_index] for ctx in CTX_ORDER]
            line, = ax.plot(
                x_values,
                y_values,
                color=style["color"],
                marker=style["marker"],
                markerfacecolor="white",
                markeredgewidth=0.85,
                label=arch,
                zorder=4,
            )
            if ax is axes[0]:
                legend_handles.append(line)

        ax.set_title(MODEL_LABELS[model], pad=3)
        ax.set_xlim(-0.35, 2.35)
        ax.set_xticks(x_values)
        ax.set_xticklabels(
            [f"{label}\n{token:.0f} tok" for label, token in zip(CTX_LABELS, token_values)],
            rotation=16,
            ha="right",
        )
        ax.set_ylim(0.35, 0.58)
        ax.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55])
        ax.grid(axis="y", color="#D8D8D8", linestyle="--", linewidth=0.5, alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("F1 score")

    legend = fig.legend(
        handles=legend_handles,
        labels=list(ARCH_STYLE.keys()),
        loc="upper center",
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        borderpad=0.35,
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 0.98),
    )
    legend.get_frame().set_linewidth(0.5)
    legend.get_frame().set_edgecolor("#BDBDBD")

    pdf_path = OUTPUT_DIR / "compression_tradeoff.pdf"
    png_path = OUTPUT_DIR / "compression_tradeoff.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    draw_tradeoff()
