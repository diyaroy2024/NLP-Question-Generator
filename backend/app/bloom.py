
"""Bloom's Taxonomy handling: action verbs, prompt templates, difficulty mapping
and semantic classification of an arbitrary question into a Bloom level."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np


BLOOM_ORDER: List[str] = [
    "remember",
    "understand",
    "apply",
    "analyze",
    "evaluate",
    "create",
]


# Canonical action verbs per cognitive level.
BLOOM_VERBS: Dict[str, List[str]] = {
    "remember": [
        "define", "list", "state", "recall", "identify", "name"
    ],
    "understand": [
        "explain", "describe", "summarise", "summarize",
        "interpret", "illustrate"
    ],
    "apply": [
        "apply", "demonstrate", "compute", "calculate",
        "solve", "use", "implement"
    ],
    "analyze": [
        "analyse", "analyze", "compare", "differentiate",
        "examine", "categorise", "categorize"
    ],
    "evaluate": [
        "evaluate", "justify", "critique", "assess",
        "argue", "defend"
    ],
    "create": [
        "design", "formulate", "propose", "construct",
        "build", "develop", "devise"
    ],
}


# Natural-language descriptions used as semantic classification prototypes.
BLOOM_PROTOTYPES: Dict[str, str] = {
    "remember": (
        "recall facts, definitions, names and basic terminology "
        "from memory"
    ),
    "understand": (
        "explain ideas, describe concepts, summarize information "
        "and interpret meaning"
    ),
    "apply": (
        "use learned knowledge, methods or procedures to solve "
        "a problem in a practical situation"
    ),
    "analyze": (
        "break information into parts, compare ideas and examine "
        "relationships, patterns or differences"
    ),
    "evaluate": (
        "make a justified judgment, assess alternatives and "
        "critique something using criteria and evidence"
    ),
    "create": (
        "design, formulate, develop or construct a new solution, "
        "plan, model or original product"
    ),
}


# Bloom cognitive level -> intrinsic difficulty.
BLOOM_DIFFICULTY: Dict[str, str] = {
    "remember": "easy",
    "understand": "easy",
    "apply": "medium",
    "analyze": "medium",
    "evaluate": "hard",
    "create": "hard",
}


# Difficulty -> possible Bloom levels.
DIFFICULTY_BLOOM_LEVELS: Dict[str, List[str]] = {
    "easy": ["remember", "understand"],
    "medium": ["apply", "analyze"],
    "hard": ["evaluate", "create"],
}


MARKS_BY_DIFFICULTY: Dict[str, int] = {
    "easy": 1,
    "medium": 3,
    "hard": 5,
}


# Prompt scaffolds fed to the question-generation model per Bloom level.
BLOOM_PROMPTS: Dict[str, str] = {
    "remember": (
        "Write one concise university exam question that assesses recall "
        "of the key idea, without mentioning Bloom's taxonomy."
    ),
    "understand": (
        "Write one clear university exam question that checks understanding "
        "of the key idea, without a generic instruction preface."
    ),
    "apply": (
        "Write one practical university exam question that asks the student "
        "to use the source concept in a concrete situation."
    ),
    "analyze": (
        "Write one university exam question that asks the student to examine "
        "a relationship, contrast, or step in the source."
    ),
    "evaluate": (
        "Write one university exam question that asks for a justified judgment "
        "supported by evidence from the source."
    ),
    "create": (
        "Write one university exam question that asks the student to propose "
        "a coherent solution grounded in the source."
    ),
}


def verb_for(level: str) -> str:
    """Return a representative action verb for a Bloom level."""
    return BLOOM_VERBS.get(level, ["discuss"])[0].capitalize()


def difficulty_for(level: str) -> str:
    """Return the difficulty associated with a Bloom level."""
    return BLOOM_DIFFICULTY.get(level, "medium")


def marks_for(difficulty: str) -> int:
    """Return the default marks associated with a difficulty."""
    return MARKS_BY_DIFFICULTY.get(difficulty, 3)


def _has_action_verb(text: str, verb: str) -> bool:
    """Match a complete action verb, avoiding accidental substring matches."""
    pattern = rf"\b{re.escape(verb.lower())}\b"
    return re.search(pattern, text.lower()) is not None


# Explicit question-task patterns.
# These patterns take priority over semantic similarity because they
# identify what the question is asking the student to do.
BLOOM_TASK_PATTERNS: Dict[str, List[str]] = {
    "create": [
        r"\bdesign\b",
        r"\bdevelop\b",
        r"\bformulate\b",
        r"\bpropose\b",
        r"\bconstruct\b",
        r"\bdevise\b",
        r"\bbuild\b",
        r"\bcreate\b",
        r"\bdraft\b",
    ],

    "evaluate": [
        r"\bevaluate\b",
        r"\bjustify\b",
        r"\bcritique\b",
        r"\bassess\b",
        r"\bdefend your\b",
        r"\bargue for\b",
        r"\bwhich .{0,60}\b(?:better|best|preferable)\b",
        r"\bto what extent\b",
    ],

    "analyze": [
        r"\banaly[sz]e\b",
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\bdifferentiate\b",
        r"\bdistinguish\b",
        r"\bexamine\b",
        r"\bbreak down\b",
        r"\bclassify\b",
        r"\bcategorize\b",
        r"\bcategorise\b",
        r"\brelationship between\b",
        r"\bdifference between\b",
    ],

    "apply": [
        r"\bapply\b",
        r"\bimplement\b",
        r"\bdemonstrate\b",
        r"\bcalculate\b",
        r"\bcompute\b",
        r"\bsolve\b",
        r"\busing .{1,100}\b(?:determine|find|calculate|compute)\b",
        r"\bhow would you use\b",
        r"\bhow can .{1,80}\b(?:be used|be applied)\b",
        r"\bwhat would happen if\b",
        r"\bsolve the following\b",
    ],

    "understand": [
        r"\bexplain\b",
        r"\bdescribe\b",
        r"\bsummarize\b",
        r"\bsummarise\b",
        r"\binterpret\b",
        r"\billustrate\b",
        r"\bhow does .{1,100}\bwork\b",
        r"\bwhy does\b",
        r"\bwhy do\b",
        r"\bin your own words\b",
    ],

    "remember": [
        r"\bdefine\b",
        r"\blist\b",
        r"\bstate\b",
        r"\brecall\b",
        r"\bname\b",
        r"\bidentify\b",
        r"\bwhat is\b",
        r"\bwhat are\b",
        r"\bwho is\b",
        r"\bwhen did\b",
        r"\bwhere is\b",
        r"\bwhich of the following is\b",
    ],
}


def _explicit_bloom_level(question: str) -> Optional[str]:
    """
    Identify the cognitive task from explicit question wording.

    Higher-order tasks are checked before lower-order tasks so that,
    for example, 'What is the difference between...' is classified
    as Analyze rather than Remember.
    """
    text = re.sub(r"\s+", " ", question.lower()).strip()

    # Special cases where a question starts with 'What is'.
    # These ask for comparison or judgment, not simple recall.
    if re.search(
        r"\bwhat is the difference between\b",
        text,
    ):
        return "analyze"

    if re.search(
        r"\bwhat is the relationship between\b",
        text,
    ):
        return "analyze"

    if re.search(
        r"\bwhat is the best\b|\bwhat is better\b",
        text,
    ):
        if re.search(
            r"\bjustify\b|\bgive reasons\b|\bbased on\b",
            text,
        ):
            return "evaluate"

    # Check tasks in descending cognitive complexity.
    priority = [
        "create",
        "evaluate",
        "analyze",
        "apply",
        "understand",
        "remember",
    ]

    for level in priority:
        for pattern in BLOOM_TASK_PATTERNS[level]:
            if re.search(pattern, text):
                return level

    return None


class BloomClassifier:
    """Classify a question into one of the six Bloom cognitive levels.

    Explicit question tasks are checked first. Semantic similarity is
    used only when the question does not contain a recognizable task.

    The optional hint parameter is retained for backwards compatibility.
    It does not influence classification.
    """

    def __init__(self, embedder):
        self.embedder = embedder

        prototype_texts = [
            BLOOM_PROTOTYPES[level] for level in BLOOM_ORDER
        ]

        self._proto_matrix = np.asarray(
            embedder.encode(
                prototype_texts,
                normalize_embeddings=True,
            )
        )

    def classify(
        self,
        question: str,
        hint: Optional[str] = None,
    ) -> str:
        """Classify a question independently of its requested Bloom level."""

        text = (question or "").strip()

        # Never assign a Bloom level to an empty question.
        if not text:
            return ""

        # Step 1: Use explicit task wording when available.
        explicit_level = _explicit_bloom_level(text)

        if explicit_level:
            return explicit_level

        # Step 2: Use semantic similarity as a fallback.
        vec = np.asarray(
            self.embedder.encode(
                [text],
                normalize_embeddings=True,
            )
        )

        scores = np.asarray(
            vec @ self._proto_matrix.T
        ).ravel().astype(float)

        # Step 3: Apply only a small verb boost as a fallback.
        lowered = text.lower()

        for i, level in enumerate(BLOOM_ORDER):
            if any(
                _has_action_verb(lowered, verb)
                for verb in BLOOM_VERBS[level]
            ):
                scores[i] += 0.05

        return BLOOM_ORDER[int(np.argmax(scores))]
