"""Dataset loading and synthetic mini-CLEVR generator for local verification."""

import json
from pathlib import Path
import random
from typing import Any

from neurosymbolic import CLEVRSceneGraph, parse_question_to_program


def load_clevr_questions(
    questions_path: Path,
    max_questions: int = 25000,
    max_images: int = 5000,
) -> list[dict[str, Any]]:
    """Load CLEVR questions JSON filtered to at most ``max_images`` distinct images."""
    with open(questions_path, "r", encoding="utf-8") as f:
        raw_questions = json.load(f)["questions"]

    selected: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    for q in raw_questions:
        img_name = q["image_filename"]
        if img_name not in seen_images:
            if len(seen_images) >= max_images:
                continue
            seen_images.add(img_name)
        selected.append(q)
        if len(selected) >= max_questions:
            break
    return selected


def load_clevr_scenes(scenes_path: Path) -> dict[str, CLEVRSceneGraph]:
    """Load CLEVR ground-truth scene graphs indexed by ``image_filename``."""
    with open(scenes_path, "r", encoding="utf-8") as f:
        raw_scenes = json.load(f)["scenes"]
    return {scene["image_filename"]: CLEVRSceneGraph(scene) for scene in raw_scenes}


def generate_synthetic_clevr_subset(
    output_root: Path,
    num_images: int = 20,
    questions_per_image: int = 5,
    seed: int = 42,
) -> Path:
    """Create a lightweight synthetic CLEVR-compatible dataset for smoke tests."""
    rng = random.Random(seed)
    colors = ["red", "blue", "green", "yellow", "purple", "cyan"]
    shapes = ["cube", "sphere", "cylinder"]
    sizes = ["large", "small"]
    materials = ["rubber", "metal"]

    (output_root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_root / "questions").mkdir(parents=True, exist_ok=True)
    (output_root / "scenes").mkdir(parents=True, exist_ok=True)

    scenes: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []

    for img_idx in range(num_images):
        img_name = f"CLEVR_train_{img_idx:06d}.png"
        num_objs = rng.randint(3, 6)
        objs = []
        for _ in range(num_objs):
            objs.append({
                "color": rng.choice(colors),
                "shape": rng.choice(shapes),
                "size": rng.choice(sizes),
                "material": rng.choice(materials),
                "3d_coords": [
                    round(rng.uniform(-3.0, 3.0), 3),
                    round(rng.uniform(-3.0, 3.0), 3),
                    0.35,
                ],
            })
        scene_dict = {"image_filename": img_name, "objects": objs}
        scenes.append(scene_dict)
        sg = CLEVRSceneGraph(scene_dict)

        for q_idx in range(questions_per_image):
            obj_a = rng.choice(objs)
            obj_b = rng.choice(objs)
            rel_phrase = rng.choice(["left of", "right of", "in front of", "behind"])
            q_type = q_idx % 4
            if q_type == 0:
                q_text = f"How many {obj_a['color']} {obj_a['shape']}s are {rel_phrase} the {obj_b['color']} {obj_b['shape']}?"
            elif q_type == 1:
                q_text = f"Is there a {obj_a['size']} {obj_a['color']} {obj_a['shape']} {rel_phrase} the {obj_b['material']} {obj_b['shape']}?"
            elif q_type == 2:
                q_text = f"What color is the {obj_a['size']} {obj_a['shape']} {rel_phrase} the {obj_b['color']} {obj_b['shape']}?"
            else:
                q_text = f"How many {obj_a['material']} {obj_a['shape']}s are there?"

            prog = parse_question_to_program(q_text)
            from neurosymbolic import execute_program
            ans, _ = execute_program(sg, prog)
            questions.append({
                "image_filename": img_name,
                "question": q_text,
                "answer": ans,
                "question_index": len(questions),
                "program": [{"type": op} for op in prog],
            })

    with open(output_root / "scenes" / "CLEVR_train_scenes.json", "w", encoding="utf-8") as f:
        json.dump({"scenes": scenes}, f, indent=2)
    with open(output_root / "questions" / "CLEVR_train_questions.json", "w", encoding="utf-8") as f:
        json.dump({"questions": questions}, f, indent=2)

    return output_root
