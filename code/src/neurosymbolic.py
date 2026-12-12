"""Neurosymbolic visual reasoning pipeline: Scene Graph, Symbolic Parser, and Program Executor."""

from dataclasses import dataclass
import re
from typing import Any


COLORS = ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")
SHAPES = ("cube", "sphere", "cylinder")
SIZES = ("large", "small")
MATERIALS = ("rubber", "metal")

RELATION_PATTERNS: list[tuple[str, str]] = [
    (r"(?:positioned\s+)?(?:to\s+the\s+left\s+of|on\s+the\s+left\s+side\s+of|left\s+of)", "left"),
    (r"(?:positioned\s+)?(?:to\s+the\s+right\s+of|on\s+the\s+right\s+side\s+of|right\s+of)", "right"),
    (r"(?:positioned\s+in\s+front\s+of|in\s+front\s+of|ahead\s+of|closer\s+to\s+the\s+camera\s+than)", "front"),
    (r"(?:positioned\s+behind|in\s+back\s+of|behind|further\s+back\s+than)", "behind"),
]

RELATION_SPLIT_REGEX = re.compile(
    r"(" + "|".join(pattern for pattern, _ in RELATION_PATTERNS) + r")",
    flags=re.IGNORECASE,
)


@dataclass
class SceneObject:
    """Single object node in a CLEVR symbolic scene graph."""

    obj_id: int
    color: str
    shape: str
    size: str
    material: str
    coords: tuple[float, float, float]


class CLEVRSceneGraph:
    """Symbolic scene graph built from CLEVR ground-truth object annotations."""

    def __init__(self, scene_dict: dict[str, Any]) -> None:
        self.image_filename: str = scene_dict.get("image_filename", "")
        self.objects: list[SceneObject] = []
        for idx, obj in enumerate(scene_dict.get("objects", [])):
            coords = tuple(obj.get("3d_coords", (0.0, 0.0, 0.0)))
            self.objects.append(
                SceneObject(
                    obj_id=idx,
                    color=obj["color"].lower(),
                    shape=obj["shape"].lower(),
                    size=obj["size"].lower(),
                    material=obj["material"].lower(),
                    coords=(float(coords[0]), float(coords[1]), float(coords[2])),
                )
            )
        self.relationships: dict[str, list[list[int]]] = scene_dict.get(
            "relationships", self._compute_spatial_relationships()
        )

    def _compute_spatial_relationships(self) -> dict[str, list[list[int]]]:
        """Fallback spatial relationship computation from 3D coordinates."""
        rels: dict[str, list[list[int]]] = {
            "left": [[] for _ in self.objects],
            "right": [[] for _ in self.objects],
            "front": [[] for _ in self.objects],
            "behind": [[] for _ in self.objects],
        }
        for i, obj_i in enumerate(self.objects):
            for j, obj_j in enumerate(self.objects):
                if i == j:
                    continue
                if obj_j.coords[0] < obj_i.coords[0]:
                    rels["left"][i].append(j)
                elif obj_j.coords[0] > obj_i.coords[0]:
                    rels["right"][i].append(j)
                if obj_j.coords[1] < obj_i.coords[1]:
                    rels["front"][i].append(j)
                elif obj_j.coords[1] > obj_i.coords[1]:
                    rels["behind"][i].append(j)
        return rels


def _extract_clause_filters(clause: str) -> list[str]:
    """Extract ordered symbolic filter operators from a noun-phrase clause."""
    ops: list[str] = []
    tokens = set(re.findall(r"[a-z]+", clause.lower()))
    for size in SIZES:
        if size in tokens:
            ops.append(f"filter_size({size})")
    for color in COLORS:
        if color in tokens:
            ops.append(f"filter_color({color})")
    for material in MATERIALS:
        if material in tokens:
            ops.append(f"filter_material({material})")
    for shape in SHAPES:
        if shape in tokens:
            ops.append(f"filter_shape({shape})")
    return ops


def _detect_query_operator(question_lower: str) -> str:
    """Map question intent to the terminal symbolic reasoning operator."""
    if any(
        stem in question_lower
        for stem in ("how many", "what is the number of", "count how many", "count the")
    ):
        return "count"
    if any(
        stem in question_lower
        for stem in ("what color", "which color", "color of", "identify the color")
    ):
        return "query_color"
    if any(
        stem in question_lower
        for stem in ("what shape", "which shape", "shape of", "identify the shape")
    ):
        return "query_shape"
    if any(
        stem in question_lower
        for stem in ("what size", "which size", "size of", "identify the size")
    ):
        return "query_size"
    if any(
        stem in question_lower
        for stem in ("what material", "which material", "material of", "identify the material")
    ):
        return "query_material"
    return "exist"


def _match_relation(text: str) -> str | None:
    lowered = text.lower()
    for pattern, rel_name in RELATION_PATTERNS:
        if re.search(pattern, lowered):
            return rel_name
    return None


def parse_question_to_program(
    question: str,
    allow_relations: bool = True,
) -> list[str]:
    """Parse a natural-language visual question into an ordered symbolic program.

    Canonicalizes paraphrased stems and spatial expressions so meaning-preserving
    paraphrases map to the same symbolic operator sequence.
    """
    q_lower = question.lower().strip()
    parts = RELATION_SPLIT_REGEX.split(q_lower)

    program: list[str] = ["scene"]
    if len(parts) >= 3 and allow_relations:
        # Format: <target_clause> <relation> <reference_clause>
        target_clause = parts[0]
        rel_op = _match_relation(parts[1])
        ref_clause = " ".join(parts[2:])

        program.extend(_extract_clause_filters(ref_clause))
        if rel_op:
            program.append(f"relate({rel_op})")
        program.extend(_extract_clause_filters(target_clause))
    else:
        program.extend(_extract_clause_filters(q_lower))

    program.append(_detect_query_operator(q_lower))
    return program


def extract_clevr_program_trace(clevr_program: list[dict[str, Any]]) -> list[str]:
    """Convert a ground-truth CLEVR program JSON list into canonical operator strings."""
    trace: list[str] = []
    for step in clevr_program:
        op_type = step.get("type", "unknown")
        value_inputs = step.get("value_inputs", [])
        if value_inputs:
            trace.append(f"{op_type}({','.join(str(v) for v in value_inputs)})")
        else:
            trace.append(op_type)
    return trace


def execute_program(
    scene_graph: CLEVRSceneGraph,
    program: list[str],
) -> tuple[str, list[str]]:
    """Execute a symbolic program deterministically on a CLEVR scene graph.

    Returns:
        (predicted_answer, reasoning_trace)
    """
    active_ids: list[int] = [obj.obj_id for obj in scene_graph.objects]
    obj_by_id = {obj.obj_id: obj for obj in scene_graph.objects}
    executed_trace: list[str] = []

    for op in program:
        executed_trace.append(op)
        if op == "scene":
            active_ids = [obj.obj_id for obj in scene_graph.objects]
        elif op.startswith("filter_color("):
            val = op[len("filter_color("):-1]
            active_ids = [oid for oid in active_ids if obj_by_id[oid].color == val]
        elif op.startswith("filter_shape("):
            val = op[len("filter_shape("):-1]
            active_ids = [oid for oid in active_ids if obj_by_id[oid].shape == val]
        elif op.startswith("filter_size("):
            val = op[len("filter_size("):-1]
            active_ids = [oid for oid in active_ids if obj_by_id[oid].size == val]
        elif op.startswith("filter_material("):
            val = op[len("filter_material("):-1]
            active_ids = [oid for oid in active_ids if obj_by_id[oid].material == val]
        elif op.startswith("relate("):
            rel = op[len("relate("):-1]
            rel_table = scene_graph.relationships.get(rel, [])
            next_ids: set[int] = set()
            for oid in active_ids:
                if oid < len(rel_table):
                    next_ids.update(rel_table[oid])
            active_ids = sorted(next_ids)
        elif op == "count":
            return str(len(active_ids)), executed_trace
        elif op == "exist":
            return ("yes" if len(active_ids) > 0 else "no"), executed_trace
        elif op == "query_color":
            ans = obj_by_id[active_ids[0]].color if active_ids else "unknown"
            return ans, executed_trace
        elif op == "query_shape":
            ans = obj_by_id[active_ids[0]].shape if active_ids else "unknown"
            return ans, executed_trace
        elif op == "query_size":
            ans = obj_by_id[active_ids[0]].size if active_ids else "unknown"
            return ans, executed_trace
        elif op == "query_material":
            ans = obj_by_id[active_ids[0]].material if active_ids else "unknown"
            return ans, executed_trace

    return ("yes" if active_ids else "no"), executed_trace


class NeurosymbolicReasoner:
    """End-to-end neurosymbolic wrapper combining scene graph lookup with symbolic execution."""

    def __init__(self, scenes_by_filename: dict[str, CLEVRSceneGraph], allow_relations: bool = True) -> None:
        self.scenes_by_filename = scenes_by_filename
        self.allow_relations = allow_relations

    def predict(self, image_filename: str, question: str) -> tuple[str, list[str]]:
        """Predict (answer, reasoning_trace) for an image-question pair."""
        scene = self.scenes_by_filename.get(image_filename)
        program = parse_question_to_program(question, allow_relations=self.allow_relations)
        if scene is None:
            return "unknown", program
        return execute_program(scene, program)
