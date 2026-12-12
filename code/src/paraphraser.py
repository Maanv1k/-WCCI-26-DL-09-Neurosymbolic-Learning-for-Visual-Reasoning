"""Template-based meaning-preserving and noisy paraphrase generators for CLEVR questions."""

import re


_SPATIAL_REWRITES: dict[str, list[tuple[str, str]]] = {
    "to the left of": [
        ("to the left of", "left of"),
        ("to the left of", "on the left side of"),
        ("to the left of", "positioned to the left of"),
    ],
    "left of": [
        ("left of", "to the left of"),
        ("left of", "on the left side of"),
        ("left of", "positioned left of"),
    ],
    "to the right of": [
        ("to the right of", "right of"),
        ("to the right of", "on the right side of"),
        ("to the right of", "positioned to the right of"),
    ],
    "right of": [
        ("right of", "to the right of"),
        ("right of", "on the right side of"),
        ("right of", "positioned right of"),
    ],
    "in front of": [
        ("in front of", "ahead of"),
        ("in front of", "positioned in front of"),
        ("in front of", "closer to the camera than"),
    ],
    "behind": [
        ("behind", "in back of"),
        ("behind", "positioned behind"),
        ("behind", "further back than"),
    ],
}

_STEM_REWRITES: list[tuple[str, list[str]]] = [
    ("how many ", ["what is the number of ", "count how many ", "tell me how many "]),
    ("is there a ", ["does the scene contain a ", "can you find a ", "is a "]),
    ("is there an ", ["does the scene contain an ", "can you find an ", "is an "]),
    ("are there any ", ["does the scene contain any ", "can you see any ", "are any "]),
    ("what color is ", ["which color is ", "what is the color of ", "identify the color of "]),
    ("what shape is ", ["which shape is ", "what is the shape of ", "identify the shape of "]),
    ("what size is ", ["which size is ", "what is the size of ", "identify the size of "]),
    ("what material is ", ["which material is ", "what is the material of ", "identify the material of "]),
]

_NOISY_SYNONYMS: list[tuple[str, str]] = [
    ("cube", "block"),
    ("sphere", "ball"),
    ("cylinder", "can"),
    ("shiny", "glossy"),
    ("matte", "dull"),
    ("large", "big"),
    ("small", "tiny"),
    ("rubber", "matte"),
    ("metal", "metallic"),
]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def generate_paraphrases(question: str, k: int = 3) -> list[str]:
    """Generate K meaning-preserving template paraphrases without external LLM dependencies."""
    q_clean = _normalize_whitespace(question)
    q_lower = q_clean.lower()
    candidates: list[str] = []

    for phrase, replacements in _SPATIAL_REWRITES.items():
        if phrase in q_lower:
            for src, dst in replacements:
                rewritten = re.sub(re.escape(src), dst, q_lower, count=1)
                if rewritten != q_lower and rewritten not in candidates:
                    candidates.append(rewritten)

    for stem, replacements in _STEM_REWRITES:
        if q_lower.startswith(stem):
            for rep in replacements:
                rewritten = rep + q_lower[len(stem):]
                if rewritten != q_lower and rewritten not in candidates:
                    candidates.append(rewritten)

    # Fallback deterministic framing variations so we always return K distinct paraphrases.
    fallbacks = [
        f"in this image, {q_lower}",
        f"looking at the scene, {q_lower}",
        f"based on the picture, {q_lower}",
        f"for the objects shown, {q_lower}",
    ]
    for fb in fallbacks:
        if len(candidates) >= k:
            break
        if fb not in candidates:
            candidates.append(fb)

    return candidates[:k]


def generate_noisy_paraphrases(question: str, k: int = 3) -> list[str]:
    """Generate K slightly ambiguous/noisy paraphrases for Ablation B."""
    base_paraphrases = generate_paraphrases(question, k=k)
    noisy: list[str] = []

    for idx, p in enumerate(base_paraphrases):
        variant = p
        applied = False
        for src, dst in _NOISY_SYNONYMS:
            if re.search(rf"\b{re.escape(src)}\b", variant):
                variant = re.sub(rf"\b{re.escape(src)}\b", dst, variant, count=1)
                applied = True
                if idx % 2 == 0:
                    break
        if not applied:
            # Drop leading determiner or punctuation to simulate colloquial noise
            variant = re.sub(r"\b(the|a|an)\b", "", variant, count=1)
        if idx == 1:
            variant = variant.replace("?", "").strip()
        noisy.append(_normalize_whitespace(variant))

    return noisy[:k]
