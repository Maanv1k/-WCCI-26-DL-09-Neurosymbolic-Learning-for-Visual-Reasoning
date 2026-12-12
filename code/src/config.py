"""Configuration and path resolution for WCCI-26-DL-09 experiments."""

from dataclasses import dataclass
from pathlib import Path
import os


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ProjectConfig:
    """Hyperparameters and dataset limits matching the WCCI-26-DL-09 roadmap."""

    clevr_root: str = ""
    max_images: int = 5000
    max_questions: int = 25000
    eval_subset_size: int = 500
    num_paraphrases: int = 3
    image_size: int = 128
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    embed_dim: int = 64
    hidden_dim: int = 128
    max_question_len: int = 40
    max_trace_len: int = 16
    seed: int = 42
    output_dir: Path = REPO_ROOT / "results"
    weights_dir: Path = REPO_ROOT / "results" / "weights"
    figures_dir: Path = REPO_ROOT / "results" / "figures"
    tables_dir: Path = REPO_ROOT / "results" / "tables"


def resolve_clevr_root(explicit_root: str | None = None) -> Path | None:
    """Locate CLEVR_v1.0 across environment variables, Kaggle, Colab, or local paths."""
    candidates: list[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("CLEVR_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    candidates.extend([
        Path("/kaggle/input/clevr-dataset/CLEVR_v1.0"),
        Path("/kaggle/input/clevr-v10/CLEVR_v1.0"),
        Path("/kaggle/working/CLEVR_v1.0"),
        Path("/content/CLEVR_v1.0"),
        REPO_ROOT / "data" / "raw" / "CLEVR_v1.0",
    ])

    for path in candidates:
        if path.exists() and (path / "questions").exists():
            return path

    # Auto-discover any attached Kaggle dataset or notebook output under /kaggle/input
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for q_file in kaggle_input.rglob("CLEVR_train_questions.json"):
            return q_file.parent.parent
    return None
