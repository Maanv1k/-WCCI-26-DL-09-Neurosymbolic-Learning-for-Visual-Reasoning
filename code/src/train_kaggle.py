"""Kaggle-ready training and evaluation script for NeuralVQA, NeuralTracePredictor, and Neurosymbolic pipeline."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from config import ProjectConfig, resolve_clevr_root
from dataset import load_clevr_questions, load_clevr_scenes
from evaluate import run_evaluation_from_paths
from metrics import compute_accuracy, compute_eslp, summarize_scores
from neural_vqa import NeuralTracePredictor, NeuralVQA, PAD_TOKEN, Vocab
from neurosymbolic import parse_question_to_program
from paraphraser import generate_noisy_paraphrases, generate_paraphrases


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CLEVRTrainingDataset(Dataset):
    """PyTorch Dataset yielding (image_tensor, question_ids, answer_id, trace_ids)."""

    def __init__(
        self,
        questions: list[dict],
        image_dir: Path,
        q_vocab: Vocab,
        op_vocab: Vocab,
        answer_to_idx: dict[str, int],
        image_size: int = 128,
        max_q_len: int = 40,
        max_trace_len: int = 12,
    ) -> None:
        self.questions = questions
        self.image_dir = image_dir
        self.q_vocab = q_vocab
        self.op_vocab = op_vocab
        self.answer_to_idx = answer_to_idx
        self.max_q_len = max_q_len
        self.max_trace_len = max_trace_len
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int):
        q = self.questions[idx]
        img_path = self.image_dir / q["image_filename"]
        with Image.open(img_path).convert("RGB") as img:
            img_tensor = self.transform(img)

        q_ids = torch.tensor(self.q_vocab.encode(q["question"], self.max_q_len), dtype=torch.long)
        ans_id = torch.tensor(self.answer_to_idx[str(q["answer"])], dtype=torch.long)

        ops = parse_question_to_program(q["question"])
        pad_id = self.op_vocab.token_to_idx[PAD_TOKEN]
        op_ids = [self.op_vocab.token_to_idx.get(op, pad_id) for op in ops][:self.max_trace_len]
        op_ids.extend([pad_id] * (self.max_trace_len - len(op_ids)))
        trace_tensor = torch.tensor(op_ids, dtype=torch.long)
        return img_tensor, q_ids, ans_id, trace_tensor


def train_and_evaluate(cfg: ProjectConfig, clevr_root: Path) -> None:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    questions_path = clevr_root / "questions" / "CLEVR_train_questions.json"
    scenes_path = clevr_root / "scenes" / "CLEVR_train_scenes.json"
    image_dir = clevr_root / "images" / "train"

    questions = load_clevr_questions(questions_path, cfg.max_questions, cfg.max_images)
    print(f"Loaded {len(questions)} questions across <= {cfg.max_images} images.")

    split_idx = int(0.85 * len(questions))
    train_qs = questions[:split_idx]
    val_qs = questions[split_idx:]

    q_vocab = Vocab()
    q_vocab.build_from_texts([q["question"] for q in train_qs])

    op_vocab = Vocab(specials=(PAD_TOKEN,))
    for q in train_qs:
        for op in parse_question_to_program(q["question"]):
            op_vocab.add_token(op)

    answers = sorted({str(q["answer"]) for q in questions})
    answer_to_idx = {a: i for i, a in enumerate(answers)}
    idx_to_answer = {i: a for a, i in answer_to_idx.items()}

    train_ds = CLEVRTrainingDataset(
        train_qs, image_dir, q_vocab, op_vocab, answer_to_idx, cfg.image_size, cfg.max_question_len, cfg.max_trace_len
    )
    val_ds = CLEVRTrainingDataset(
        val_qs, image_dir, q_vocab, op_vocab, answer_to_idx, cfg.image_size, cfg.max_question_len, cfg.max_trace_len
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=2)

    vqa_model = NeuralVQA(len(q_vocab), len(answers), cfg.embed_dim, cfg.hidden_dim).to(device)
    trace_model = NeuralTracePredictor(len(q_vocab), len(op_vocab), cfg.embed_dim, cfg.hidden_dim, cfg.max_trace_len).to(device)

    vqa_opt = torch.optim.Adam(vqa_model.parameters(), lr=cfg.learning_rate)
    trace_opt = torch.optim.Adam(trace_model.parameters(), lr=cfg.learning_rate)
    ce_loss = nn.CrossEntropyLoss()
    trace_loss_fn = nn.CrossEntropyLoss(ignore_index=op_vocab.token_to_idx[PAD_TOKEN])

    for epoch in range(1, cfg.epochs + 1):
        vqa_model.train()
        trace_model.train()
        total_vqa_loss, total_trace_loss = 0.0, 0.0
        for imgs, q_ids, ans_ids, trace_ids in train_loader:
            imgs, q_ids = imgs.to(device), q_ids.to(device)
            ans_ids, trace_ids = ans_ids.to(device), trace_ids.to(device)

            vqa_opt.zero_grad()
            vqa_logits = vqa_model(imgs, q_ids)
            loss_vqa = ce_loss(vqa_logits, ans_ids)
            loss_vqa.backward()
            vqa_opt.step()

            trace_opt.zero_grad()
            trace_logits = trace_model(q_ids)
            loss_tr = trace_loss_fn(trace_logits.view(-1, len(op_vocab)), trace_ids.view(-1))
            loss_tr.backward()
            trace_opt.step()

            total_vqa_loss += loss_vqa.item()
            total_trace_loss += loss_tr.item()

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | "
            f"VQA Loss: {total_vqa_loss / len(train_loader):.4f} | "
            f"Trace Loss: {total_trace_loss / len(train_loader):.4f}"
        )

    # Save weights & vocabularies
    cfg.weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save(vqa_model.state_dict(), cfg.weights_dir / "neural_vqa.pt")
    torch.save(trace_model.state_dict(), cfg.weights_dir / "neural_trace.pt")
    with open(cfg.weights_dir / "vocabs.json", "w", encoding="utf-8") as f:
        json.dump({
            "question_vocab": q_vocab.idx_to_token,
            "op_vocab": op_vocab.idx_to_token,
            "answers": answers,
        }, f, indent=2)

    # Evaluate Neural VQA Accuracy + Neural Trace ESLP on validation subset
    vqa_model.eval()
    trace_model.eval()
    neural_preds, neural_targets = [], []
    with torch.no_grad():
        for imgs, q_ids, ans_ids, _ in val_loader:
            preds = vqa_model(imgs.to(device), q_ids.to(device)).argmax(dim=-1).cpu().tolist()
            neural_preds.extend(idx_to_answer[p] for p in preds)
            neural_targets.extend(idx_to_answer[t] for t in ans_ids.tolist())

    eval_subset = val_qs[:cfg.eval_subset_size]
    neural_eslp_scores, neural_noisy_eslp = [], []
    for q in eval_subset:
        q_tensor = torch.tensor([q_vocab.encode(q["question"], cfg.max_question_len)], dtype=torch.long, device=device)
        orig_trace = trace_model.predict_traces(q_tensor, op_vocab.idx_to_token, PAD_TOKEN)[0]

        p_qs = generate_paraphrases(q["question"], k=cfg.num_paraphrases)
        p_tensor = torch.tensor([q_vocab.encode(p, cfg.max_question_len) for p in p_qs], dtype=torch.long, device=device)
        p_traces = trace_model.predict_traces(p_tensor, op_vocab.idx_to_token, PAD_TOKEN)
        neural_eslp_scores.append(compute_eslp(orig_trace, p_traces))

        n_qs = generate_noisy_paraphrases(q["question"], k=cfg.num_paraphrases)
        n_tensor = torch.tensor([q_vocab.encode(p, cfg.max_question_len) for p in n_qs], dtype=torch.long, device=device)
        n_traces = trace_model.predict_traces(n_tensor, op_vocab.idx_to_token, PAD_TOKEN)
        neural_noisy_eslp.append(compute_eslp(orig_trace, n_traces))

    n_stats = summarize_scores(neural_eslp_scores)
    n_noisy_stats = summarize_scores(neural_noisy_eslp)
    neural_rows = [
        {
            "model": "Neural (CNN+LSTM)",
            "accuracy": compute_accuracy(neural_preds, neural_targets),
            "eslp_mean": n_stats["mean"],
            "eslp_var": n_stats["variance"],
            "eslp_std": n_stats["std"],
            "n_samples": len(eval_subset),
        },
        {
            "model": "Neural (Noisy Paraphrase)",
            "accuracy": compute_accuracy(neural_preds, neural_targets),
            "eslp_mean": n_noisy_stats["mean"],
            "eslp_var": n_noisy_stats["variance"],
            "eslp_std": n_noisy_stats["std"],
            "n_samples": len(eval_subset),
        },
    ]

    rows = run_evaluation_from_paths(questions_path, scenes_path, cfg, neural_rows=neural_rows)
    print("\n=== Final Results ===")
    for r in rows:
        print(f"{r['model']:30s} | Acc: {r['accuracy']:.4f} | ESLP: {r['eslp_mean']:.4f} +/- {r['eslp_std']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate WCCI-26-DL-09 models on CLEVR.")
    parser.add_argument("--clevr-root", type=str, default=None, help="Path to CLEVR_v1.0 directory.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=5000)
    parser.add_argument("--max-questions", type=int, default=25000)
    args = parser.parse_args()

    config = ProjectConfig(
        epochs=args.epochs,
        max_images=args.max_images,
        max_questions=args.max_questions,
    )
    root = resolve_clevr_root(args.clevr_root)
    if root is None:
        raise FileNotFoundError(
            "Could not locate CLEVR_v1.0. Pass --clevr-root /path/to/CLEVR_v1.0 or set CLEVR_ROOT."
        )
    train_and_evaluate(config, root)
