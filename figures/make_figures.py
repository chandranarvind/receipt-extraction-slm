"""Regenerate every figure in figures/ from the numbers in results/.

Run from the repo root or from figures/:  python figures/make_figures.py  (needs matplotlib)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, TEAL, AMBER, RED, GREY, PURPLE = "#2563eb", "#0d9488", "#d97706", "#dc2626", "#9ca3af", "#7c3aed"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(ax, labels, vals, colors, fmt="{:.2f}", ylim=(0, 1.08)):
    b = ax.bar(labels, vals, color=colors, width=0.62, zorder=2, edgecolor="white", linewidth=1)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015, fmt.format(v),
                ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_ylim(*ylim); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)


def grouped(ax, groups, series, ylim, fmt="{:.2f}"):
    """series: list of (label, values, color)."""
    x = np.arange(len(groups)); w = 0.8 / len(series)
    for k, (label, vals, c, *f) in enumerate(series):
        sfmt = f[0] if f else fmt
        b = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w, label=label, color=c, zorder=2, edgecolor="white", linewidth=1)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.012, sfmt.format(v), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, groups); ax.set_ylim(*ylim); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=8)


def flow(name, steps, colors, w=9.6, h=1.5):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1); ax.axis("off")
    for i, s in enumerate(steps):
        c = colors[i]
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.22), 0.80, 0.56, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="none", alpha=0.12))
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.22), 0.80, 0.56, boxstyle="round,pad=0.02,rounding_size=0.08", fc="none", ec=c, lw=1.4))
        ax.text(i + 0.46, 0.5, s, ha="center", va="center", fontsize=8.6, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1.05, 0.5), xytext=(i + 0.88, 0.5), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    save(fig, name)


def scoreboard():
    # results/baselines_table.csv, finetune_table.csv, ablation_results.csv, distillation_table.csv, advanced_methods_results.csv
    names = ["Untrained 1.7B", "Claude Haiku 5.5", "Claude Sonnet 5.5", "GKD 1.7B", "Distilled 1.7B (Haiku labels)",
             "SFT 1.7B (1 epoch)", "Fine-tuned 8B", "SFT + GRPO 1.7B", "SFT 1.7B (2 epochs)"]
    tot = [0.69, 0.91, 0.91, 0.95, 0.95, 0.95, 0.96, 0.97, 0.97]
    c = [GREY, AMBER, AMBER, BLUE, BLUE, BLUE, PURPLE, BLUE, TEAL]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    b = ax.barh(names, tot, color=c, height=0.62, zorder=2, edgecolor="white", linewidth=1)
    for r, v in zip(b, tot):
        ax.text(v + 0.004, r.get_y() + r.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.set_xlim(0.6, 1.02); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel("Total-amount accuracy on 100 held-out CORD v2 receipts")
    save(fig, "scoreboard")


def baselines():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6))
    names = ["Untrained\nQwen3-1.7B", "Claude\nHaiku 5.5", "Claude\nSonnet 5.5"]
    bars(axes[0], names, [0.69, 0.91, 0.91], [GREY, AMBER, AMBER]); axes[0].set_title("Total accuracy", fontsize=9.5, color=INK)
    bars(axes[1], names, [0.584, 0.854, 0.889], [GREY, AMBER, AMBER], "{:.3f}"); axes[1].set_title("Item-name F1", fontsize=9.5, color=INK)
    save(fig, "baselines")


def finetune():
    grouped(plt.subplots(figsize=(8.6, 2.7))[1], ["Total", "Subtotal", "Tax", "Item-name F1"],
            [("Untrained Qwen3-1.7B", [0.69, 0.59, 0.81, 0.584], GREY),
             ("Claude Haiku 5.5", [0.91, 0.93, 0.97, 0.854], AMBER),
             ("Fine-tuned Qwen3-1.7B", [0.97, 0.97, 0.98, 0.869], TEAL)], (0.4, 1.06))
    save(plt.gcf(), "finetune")


def ablations():
    names = ["100\nreceipts", "400\nreceipts", "800 receipts\n(reference)", "Rank 8", "1 epoch", "Llama-3.2-1B"]
    grouped(plt.subplots(figsize=(8.6, 2.8))[1], names,
            [("Total accuracy", [0.93, 0.95, 0.97, 0.96, 0.95, 0.94], BLUE),
             ("Item-name F1", [0.769, 0.834, 0.869, 0.888, 0.812, 0.836], TEAL, "{:.3f}")], (0.7, 1.02))
    save(plt.gcf(), "ablations")


def vision():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6))
    n = ["Qwen3-VL-2B\nuntrained", "Qwen3-VL-2B\nfine-tuned", "Text 1.7B\n(CORD OCR text)"]
    bars(axes[0], n, [0.82, 0.91, 0.97], [GREY, PURPLE, TEAL]); axes[0].set_title("Total accuracy", fontsize=9.5)
    bars(axes[1], n, [0.662, 0.806, 0.869], [GREY, PURPLE, TEAL], "{:.3f}"); axes[1].set_title("Item-name F1", fontsize=9.5)
    save(fig, "vision")


def distillation():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6))
    n = ["Claude Haiku 5.5\n(teacher)", "Student on\nHaiku labels", "Student on\nhuman labels"]
    bars(axes[0], n, [0.91, 0.95, 0.96], [AMBER, BLUE, TEAL]); axes[0].set_title("Total accuracy", fontsize=9.5)
    bars(axes[1], n, [0.854, 0.844, 0.888], [AMBER, BLUE, TEAL], "{:.3f}"); axes[1].set_title("Item-name F1", fontsize=9.5)
    fig.text(0.5, -0.04, "Both students: Qwen3-1.7B, LoRA rank 8, 2 epochs, 800 receipts", ha="center", fontsize=8, color=MUTED)
    save(fig, "distillation")


def advanced_methods():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.7))
    n = ["SFT\n1 epoch", "GKD\n(from 8B)", "Fine-tuned\n8B", "SFT +\nGRPO", "SFT\n2 epochs"]
    bars(axes[0], n, [0.95, 0.95, 0.96, 0.97, 0.97], [BLUE, BLUE, PURPLE, BLUE, TEAL], ylim=(0.85, 1.0)); axes[0].set_title("Total accuracy", fontsize=9.5)
    bars(axes[1], n, [0.812, 0.796, 0.873, 0.867, 0.869], [BLUE, BLUE, PURPLE, BLUE, TEAL], "{:.3f}", (0.7, 0.92)); axes[1].set_title("Item-name F1", fontsize=9.5)
    save(fig, "advanced_methods")


def gguf_quantization():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.7))
    n = ["LoRA adapter\n(GPU)", "Q8_0\n1.83 GB", "Q4_K_M\n1.11 GB", "Q2_K\n0.78 GB"]
    bars(axes[0], n, [0.97, 0.90, 0.91, 0.0], [TEAL, BLUE, BLUE, RED]); axes[0].set_title("Total accuracy", fontsize=9.5)
    axes[0].text(3, 0.12, "0/100\nvalid JSON", ha="center", color=RED, fontsize=8, fontweight="bold")
    bars(axes[1], ["Q8_0", "Q4_K_M", "Q2_K"], [1.84, 1.28, 5.23], [BLUE, BLUE, RED], "{:.2f}s", (0, 6))
    axes[1].set_title("Seconds per receipt on a MacBook (Ollama)", fontsize=9.5)
    save(fig, "gguf_quantization")


def scorer_flow():
    flow("scorer_flow", ["CORD v2 test\nsplit (100)", "Gold JSON\n+ receipt text", "Model\noutput", "Parse &\nvalidate",
                         "5 metrics:\nvalid JSON, 3 fields,\nitem-name F1"], [GREY, TEAL, BLUE, BLUE, TEAL])


if __name__ == "__main__":
    for f in (scoreboard, baselines, finetune, ablations, vision, distillation, advanced_methods, gguf_quantization, scorer_flow):
        f()
    print("ok", sorted(p for p in os.listdir(OUT) if p.endswith(".png")))
