# Neurosymbolic Learning for Visual Reasoning (WCCI-26-DL-09)

A comparative visual question answering (VQA) and explainability benchmark evaluating **Explanation Stability under Linguistic Perturbation (ESLP)** across pure neural and neurosymbolic reasoning pipelines on the CLEVR dataset.

## Project Overview

Purely neural VQA models often produce inconsistent internal reasoning patterns when a visual question is paraphrased, even when the semantic meaning is unchanged. This repository implements and compares:

1. **Model A — Pure Neural Baseline (`CNN + LSTM` + `NeuralTracePredictor`):** A pretrained ResNet-18 visual encoder fused with an LSTM question encoder for answer prediction, paired with an LSTM sequence predictor for reasoning traces.
2. **Model B — Neurosymbolic Pipeline:** A symbolic question parser that canonicalizes natural-language questions into ordered operator programs (`scene`, `filter_*`, `relate`, `count`, `exist`, `query_*`) and executes them deterministically over CLEVR ground-truth scene graphs.

## Explanation Stability under Linguistic Perturbation (ESLP)

Given an original question $Q_0$ with reasoning trace $R_0$ and $K$ meaning-preserving paraphrases $\{Q_1, \dots, Q_K\}$ with traces $\{R_1, \dots, R_K\}$:

$$\text{Sim}(R_0, R_i) = \frac{|R_0 \cap R_i|}{|R_0|}, \qquad \text{ESLP} = \frac{1}{K} \sum_{i=1}^{K} \text{Sim}(R_0, R_i)$$

ESLP is bounded in $[0, 1]$, model-agnostic, explanation-centric, and independent of answer correctness.

## Repository Structure

```text
├── code/
│   ├── notebooks/
│   │   └── wcci_26_dl_09_kaggle.ipynb   # End-to-end Kaggle GPU training & evaluation notebook
│   ├── src/
│   │   ├── config.py                    # Experiment hyperparameters and CLEVR path resolution
│   │   ├── dataset.py                   # CLEVR subset loader and synthetic smoke-test generator
│   │   ├── evaluate.py                  # E1-E4 evaluation suite, CSV/MD tables, and figure plots
│   │   ├── metrics.py                   # ESLP, stepwise similarity, variance, and accuracy
│   │   ├── neural_vqa.py                # ResNet-18 + LSTM VQA and NeuralTracePredictor
│   │   ├── neurosymbolic.py             # Scene graph, symbolic parser, and program executor
│   │   ├── paraphraser.py               # Template-based and noisy paraphrase generators
│   │   ├── train_kaggle.py              # CLI training + evaluation entrypoint for Kaggle/GPU
│   │   └── requirements.txt
│   └── tests/
│       └── test_pipeline.py             # Unit and synthetic end-to-end integration tests
├── data/
├── paper/
└── results/
    ├── figures/                         # Generated pipeline, ESLP bar chart, and trace figures
    └── tables/                          # Quantitative CSV/Markdown tables and error analysis
```

## Setup & Local Testing

```bash
pip install -r code/src/requirements.txt
python -m unittest discover -s code/tests -v
```

## Training & Evaluation on Kaggle

1. Upload `code/notebooks/wcci_26_dl_09_kaggle.ipynb` to Kaggle Notebooks.
2. Enable **GPU (T4 x2 or P100)** and **Internet** in the notebook settings.
3. Attach a CLEVR v1.0 dataset (or let the notebook download `CLEVR_v1.0.zip` automatically).
4. Run all cells to train `NeuralVQA` and `NeuralTracePredictor` on the 5k-image / 25k-question CLEVR subset, evaluate both pipelines + ablations, and export `wcci_results.zip` containing weights, tables, and figures.

Alternatively, run via CLI:

```bash
python code/src/train_kaggle.py --clevr-root /path/to/CLEVR_v1.0 --epochs 10
```

## Results

Evaluated on a CLEVR v1.0 subset (2,000 images / 10,000 questions, 5 epochs on Kaggle GPU T4, 500-question evaluation split, $K=3$ paraphrases per question):

| Model / Setting | Accuracy | ESLP (Mean ↑) | ESLP Variance | ESLP Std | Samples |
|---|---:|---:|---:|---:|---:|
| Neural (CNN+LSTM) | 0.2413 | 0.9633 | 0.0014 | 0.0379 | 500 |
| Neural (Noisy Paraphrase) | 0.2413 | 0.9051 | 0.0031 | 0.0557 | 500 |
| Neuro-Symbolic (Full) | 0.3200 | 1.0000 | 0.0000 | 0.0000 | 500 |
| Ablation A (No Relations) | 0.2840 | 0.9007 | 0.0115 | 0.1073 | 500 |
| Ablation B (Noisy Paraphrase) | 0.3200 | 0.8293 | 0.0102 | 0.1010 | 500 |

### Architecture & Explanation Stability

![Pipeline Comparison](results/figures/fig1_pipeline.png)

![ESLP Comparison](results/figures/fig2_eslp_comparison.png)

![Qualitative Reasoning Traces](results/figures/fig3_trace_examples.png)

