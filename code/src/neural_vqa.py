"""Pure-neural baseline models: CNN+LSTM VQA and Neural Trace Predictor."""

import re
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


class Vocab:
    """Word-level vocabulary for tokenizing CLEVR questions and symbolic operators."""

    def __init__(self, specials: Sequence[str] = (PAD_TOKEN, UNK_TOKEN)) -> None:
        self.token_to_idx: dict[str, int] = {}
        self.idx_to_token: list[str] = []
        for tok in specials:
            self.add_token(tok)

    def add_token(self, token: str) -> int:
        if token not in self.token_to_idx:
            self.token_to_idx[token] = len(self.idx_to_token)
            self.idx_to_token.append(token)
        return self.token_to_idx[token]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def build_from_texts(self, texts: Sequence[str]) -> None:
        for text in texts:
            for tok in self.tokenize(text):
                self.add_token(tok)

    def encode(self, text: str, max_len: int = 40) -> list[int]:
        unk_id = self.token_to_idx.get(UNK_TOKEN, 1)
        pad_id = self.token_to_idx.get(PAD_TOKEN, 0)
        ids = [self.token_to_idx.get(tok, unk_id) for tok in self.tokenize(text)][:max_len]
        if len(ids) < max_len:
            ids.extend([pad_id] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.idx_to_token)


class NeuralVQA(nn.Module):
    """Model A: ResNet-18 visual encoder + LSTM question encoder + concatenation fusion."""

    def __init__(
        self,
        vocab_size: int,
        num_answers: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        pretrained_cnn: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained_cnn else None
        try:
            self.cnn = resnet18(weights=weights)
        except Exception:
            # Fallback when running in an offline environment without cached weights
            self.cnn = resnet18(weights=None)
        self.cnn.fc = nn.Identity()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(512 + hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_answers),
        )

    def forward(self, images: torch.Tensor, question_ids: torch.Tensor) -> torch.Tensor:
        img_feat = self.cnn(images)
        emb = self.embedding(question_ids)
        _, (h_n, _) = self.lstm(emb)
        q_feat = h_n[-1]
        fused = torch.cat([img_feat, q_feat], dim=1)
        return self.classifier(fused)


class NeuralTracePredictor(nn.Module):
    """LSTM encoder-decoder predicting a fixed-length symbolic operator sequence from text."""

    def __init__(
        self,
        vocab_size: int,
        num_operators: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        max_trace_len: int = 12,
    ) -> None:
        super().__init__()
        self.max_trace_len = max_trace_len
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.step_queries = nn.Parameter(torch.randn(1, max_trace_len, hidden_dim) * 0.02)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_operators)

    def forward(self, question_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(question_ids)
        _, (h_n, c_n) = self.encoder(emb)
        batch_size = question_ids.size(0)
        queries = self.step_queries.expand(batch_size, -1, -1)
        dec_out, _ = self.decoder(queries, (h_n, c_n))
        return self.head(dec_out)  # (B, max_trace_len, num_operators)

    @torch.no_grad()
    def predict_traces(
        self,
        question_ids: torch.Tensor,
        idx_to_op: Sequence[str],
        pad_op: str = "<pad>",
    ) -> list[list[str]]:
        logits = self.forward(question_ids)
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        traces: list[list[str]] = []
        for seq in pred_ids:
            ops = [idx_to_op[idx] for idx in seq if idx < len(idx_to_op) and idx_to_op[idx] != pad_op]
            traces.append(ops)
        return traces
