"""Evaluation suite for E1 (Accuracy), E2 (ESLP), E3 (Ablations), and E4 (Error Analysis)."""

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import ProjectConfig
from dataset import load_clevr_questions, load_clevr_scenes
from metrics import compute_accuracy, compute_eslp, summarize_scores
from neurosymbolic import NeurosymbolicReasoner, parse_question_to_program
from paraphraser import generate_noisy_paraphrases, generate_paraphrases


def draw_pipeline_diagram(save_path: Path) -> None:
    """Figure 1: Side-by-side architecture diagram of Neural VQA vs Neurosymbolic Pipeline."""
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, color: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12", facecolor=color, edgecolor="#1f2937", linewidth=1.3
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, fontweight="bold")

    ax.text(2.4, 4.65, "Model A: Pure Neural Baseline (CNN + LSTM)", ha="center", fontsize=10.5, fontweight="bold", color="#991b1b")
    box(0.4, 3.5, 1.7, 0.75, "Image\n(ResNet-18)", "#fee2e2")
    box(2.7, 3.5, 1.7, 0.75, "Question Q\n(LSTM Encoder)", "#fee2e2")
    box(1.55, 2.25, 1.7, 0.75, "Concat Fusion\n& MLP Head", "#fecaca")
    box(1.55, 1.0, 1.7, 0.75, "Answer + Neural\nTrace Predictor", "#fca5a5")
    ax.annotate("", xy=(2.1, 3.0), xytext=(1.25, 3.5), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(2.7, 3.0), xytext=(3.55, 3.5), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(2.4, 1.75), xytext=(2.4, 2.25), arrowprops=dict(arrowstyle="->", lw=1.4))

    ax.plot([5.0, 5.0], [0.5, 4.8], linestyle="--", color="#9ca3af", linewidth=1.2)

    ax.text(7.5, 4.65, "Model B: Neurosymbolic Pipeline", ha="center", fontsize=10.5, fontweight="bold", color="#1e40af")
    box(5.5, 3.5, 1.8, 0.75, "CLEVR Scene\nGraph (Objects)", "#dbeafe")
    box(7.7, 3.5, 1.8, 0.75, "Symbolic Parser\n(Q -> Program)", "#dbeafe")
    box(6.6, 2.25, 1.8, 0.75, "Deterministic\nProgram Executor", "#bfdbfe")
    box(6.6, 1.0, 1.8, 0.75, "Answer + Exact\nReasoning Trace R", "#93c5fd")
    ax.annotate("", xy=(7.15, 3.0), xytext=(6.4, 3.5), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(7.85, 3.0), xytext=(8.6, 3.5), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.annotate("", xy=(7.5, 1.75), xytext=(7.5, 2.25), arrowprops=dict(arrowstyle="->", lw=1.4))

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_eslp_comparison(summary_rows: list[dict[str, Any]], save_path: Path) -> None:
    """Figure 2: ESLP comparison bar chart with standard deviation error bars."""
    labels = [row["model"] for row in summary_rows]
    means = [row["eslp_mean"] for row in summary_rows]
    stds = [row["eslp_std"] for row in summary_rows]
    colors = ["#ef4444" if "Neural" in lbl else ("#f59e0b" if "Ablation" in lbl else "#2563eb") for lbl in labels]

    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=180)
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors, edgecolor="#111827", linewidth=1.0, alpha=0.9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ESLP Score (Higher = More Stable)", fontsize=10)
    ax.set_title("Explanation Stability under Linguistic Perturbation (ESLP)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=15, ha="right", fontsize=9)

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_trace_examples(examples: list[dict[str, Any]], save_path: Path) -> None:
    """Figure 3: Qualitative reasoning trace comparison across paraphrases."""
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=180)
    ax.axis("off")

    if not examples:
        ax.text(0.5, 0.5, "No qualitative examples available.", ha="center", va="center")
    else:
        ex = examples[0]
        lines = [
            f"Original Question (Q0): {ex['question']}",
            f"Ground-Truth Answer: {ex['ground_truth']}   |   Neurosymbolic Answer: {ex['neurosymbolic_answer']}",
            "",
            "Neurosymbolic Reasoning Trace (Invariant across Q0..Q3):",
            "  " + " -> ".join(ex["neurosymbolic_trace_q0"]),
            "",
            "Paraphrases Evaluated:",
        ]
        for idx, p in enumerate(ex["paraphrases"], start=1):
            lines.append(f"  Q{idx}: {p}")
            lines.append(f"       Trace: {' -> '.join(ex['neurosymbolic_paraphrase_traces'][idx - 1])}")
        if ex.get("neural_trace_q0"):
            lines.append("")
            lines.append(f"Neural Trace (Q0): {' -> '.join(ex['neural_trace_q0'])}")
            for idx, nt in enumerate(ex.get("neural_paraphrase_traces", []), start=1):
                lines.append(f"Neural Trace (Q{idx}): {' -> '.join(nt)}")

        ax.text(
            0.02,
            0.96,
            "\n".join(lines),
            va="top",
            ha="left",
            family="monospace",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_neurosymbolic_suite(
    questions: list[dict[str, Any]],
    scenes_by_filename: dict[str, Any],
    eval_limit: int = 500,
    num_paraphrases: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run E1, E2, E3 (Ablations A & B), and E4 for the Neurosymbolic pipeline."""
    subset = questions[:eval_limit]
    full_reasoner = NeurosymbolicReasoner(scenes_by_filename, allow_relations=True)
    no_rel_reasoner = NeurosymbolicReasoner(scenes_by_filename, allow_relations=False)

    ns_preds, ns_targets, ns_eslp = [], [], []
    abl_a_preds, abl_a_eslp = [], []
    abl_b_eslp = []
    examples: list[dict[str, Any]] = []

    for idx, q in enumerate(subset):
        img_name = q["image_filename"]
        q_text = q["question"]
        gt_answer = str(q["answer"])
        paraphrases = generate_paraphrases(q_text, k=num_paraphrases)
        noisy_paraphrases = generate_noisy_paraphrases(q_text, k=num_paraphrases)

        ans_0, trace_0 = full_reasoner.predict(img_name, q_text)
        p_traces = [full_reasoner.predict(img_name, p)[1] for p in paraphrases]
        ns_preds.append(ans_0)
        ns_targets.append(gt_answer)
        ns_eslp.append(compute_eslp(trace_0, p_traces))

        # Ablation A: Disable spatial relation operators
        ans_a, trace_a0 = no_rel_reasoner.predict(img_name, q_text)
        p_traces_a = [no_rel_reasoner.predict(img_name, p)[1] for p in paraphrases]
        abl_a_preds.append(ans_a)
        abl_a_eslp.append(compute_eslp(trace_0, p_traces_a))

        # Ablation B: Noisy paraphrases evaluated against canonical trace_0
        noisy_traces = [full_reasoner.predict(img_name, np_q)[1] for np_q in noisy_paraphrases]
        abl_b_eslp.append(compute_eslp(trace_0, noisy_traces))

        if idx < 5:
            examples.append({
                "question": q_text,
                "ground_truth": gt_answer,
                "neurosymbolic_answer": ans_0,
                "neurosymbolic_trace_q0": trace_0,
                "paraphrases": paraphrases,
                "neurosymbolic_paraphrase_traces": p_traces,
                "noisy_paraphrases": noisy_paraphrases,
                "ablation_a_answer": ans_a,
                "ablation_a_trace": trace_a0,
            })

    ns_stats = summarize_scores(ns_eslp)
    abl_a_stats = summarize_scores(abl_a_eslp)
    abl_b_stats = summarize_scores(abl_b_eslp)

    rows = [
        {
            "model": "Neuro-Symbolic (Full)",
            "accuracy": compute_accuracy(ns_preds, ns_targets),
            "eslp_mean": ns_stats["mean"],
            "eslp_var": ns_stats["variance"],
            "eslp_std": ns_stats["std"],
            "n_samples": len(subset),
        },
        {
            "model": "Ablation A (No Relations)",
            "accuracy": compute_accuracy(abl_a_preds, ns_targets),
            "eslp_mean": abl_a_stats["mean"],
            "eslp_var": abl_a_stats["variance"],
            "eslp_std": abl_a_stats["std"],
            "n_samples": len(subset),
        },
        {
            "model": "Ablation B (Noisy Paraphrase)",
            "accuracy": compute_accuracy(ns_preds, ns_targets),
            "eslp_mean": abl_b_stats["mean"],
            "eslp_var": abl_b_stats["variance"],
            "eslp_std": abl_b_stats["std"],
            "n_samples": len(subset),
        },
    ]
    return rows, examples


def save_results_tables(rows: list[dict[str, Any]], examples: list[dict[str, Any]], cfg: ProjectConfig) -> None:
    """Persist CSV, Markdown quantitative summary table, and qualitative JSON."""
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.tables_dir / "quantitative_results.csv"
    md_path = cfg.tables_dir / "quantitative_results.md"
    err_path = cfg.tables_dir / "error_analysis.json"

    fieldnames = ["model", "accuracy", "eslp_mean", "eslp_var", "eslp_std", "n_samples"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{row[k]:.4f}" if isinstance(row[k], float) else row[k] for k in fieldnames})

    md_lines = [
        "# Quantitative Results (WCCI-26-DL-09)",
        "",
        "| Model / Setting | Accuracy | ESLP (Mean ↑) | ESLP Variance | ESLP Std | Samples |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['model']} | {row['accuracy']:.4f} | {row['eslp_mean']:.4f} | "
            f"{row['eslp_var']:.4f} | {row['eslp_std']:.4f} | {row['n_samples']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    with open(err_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)


def run_evaluation_from_paths(
    questions_path: Path,
    scenes_path: Path,
    cfg: ProjectConfig | None = None,
    neural_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run full evaluation, generate figures, and save tables."""
    cfg = cfg or ProjectConfig()
    questions = load_clevr_questions(
        questions_path, max_questions=cfg.max_questions, max_images=cfg.max_images
    )
    scenes = load_clevr_scenes(scenes_path)

    rows, examples = evaluate_neurosymbolic_suite(
        questions,
        scenes,
        eval_limit=cfg.eval_subset_size,
        num_paraphrases=cfg.num_paraphrases,
    )
    if neural_rows:
        rows = neural_rows + rows

    save_results_tables(rows, examples, cfg)
    draw_pipeline_diagram(cfg.figures_dir / "fig1_pipeline.png")
    plot_eslp_comparison(rows, cfg.figures_dir / "fig2_eslp_comparison.png")
    plot_trace_examples(examples, cfg.figures_dir / "fig3_trace_examples.png")
    return rows
