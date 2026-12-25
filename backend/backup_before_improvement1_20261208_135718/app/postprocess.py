
"""Post-processing module (data-flow diagram stage 6).

Pipeline
--------
    draft questions
      -> answer verification
      -> irrelevant / degenerate question removal
      -> duplicate removal (exact, lexical and semantic)
      -> grammatical + typographic cleanup
      -> final formatting
      -> option validation

Returns refined questions and a quality report.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

import numpy as np

from .schemas import GeneratedQuestion


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MIN_LEN = 18
MAX_LEN = 320

# Semantic similarity threshold for duplicate detection.
SEMANTIC_DUP_THRESHOLD = 0.92

# Lexical similarity threshold.
LEXICAL_DUP_THRESHOLD = 0.85

# Expected number of MCQ options.
EXPECTED_MCQ_OPTIONS = 4


# --------------------------------------------------------------------------- #
# Artefact detection
# --------------------------------------------------------------------------- #

_BAD_PATTERNS = [
    re.compile(r"^(generate|write|context|question)\s*:", re.I),
    re.compile(r"<\s*hl\s*>", re.I),
    re.compile(r"^\W+$"),
    re.compile(
        r"(\b\w+\b)(?:\s+\1\b){2,}",
        re.I,
    ),
]


# --------------------------------------------------------------------------- #
# Text normalization
# --------------------------------------------------------------------------- #

def tidy(text: str) -> str:
    """Clean whitespace, model artefacts and punctuation."""

    if not text:
        return ""

    t = str(text)

    t = re.sub(r"\s+", " ", t).strip()

    # Remove T5 highlight artefacts.
    t = re.sub(
        r"<\s*/?\s*hl\s*>",
        "",
        t,
        flags=re.I,
    )

    # Remove common model prompt prefixes.
    t = re.sub(
        r"^(?:generate|write|question|context)\s*:\s*",
        "",
        t,
        flags=re.I,
    )

    # Fix punctuation spacing.
    t = re.sub(
        r"\s+([,.;:?!])",
        r"\1",
        t,
    )

    t = re.sub(
        r"([,;:])(?=\S)",
        r"\1 ",
        t,
    )

    # Collapse repeated punctuation.
    t = re.sub(
        r"([?.!])\1+",
        r"\1",
        t,
    )

    # Normalize fill-in-the-blank markers.
    t = re.sub(
        r"_{3,}",
        "_____",
        t,
    )

    # Remove excessive spaces around quotation marks.
    t = re.sub(
        r"\s+([\"'])",
        r"\1",
        t,
    )

    t = re.sub(
        r"([\"'])\s+",
        r"\1 ",
        t,
    )

    if t:
        t = t[0].upper() + t[1:]

    return t


def finalise(
    text: str,
    is_question: bool,
) -> str:
    """Apply final punctuation and formatting."""

    t = tidy(text)

    if not t:
        return t

    if is_question:
        if not t.endswith("?"):
            t = t.rstrip(".!;:, ")
            t += "?"

    else:
        if not t.endswith((".", "?", "!", "_")):
            t += "."

    return t


def _norm(text: str) -> str:
    """Normalize text for matching and duplicate detection."""

    return re.sub(
        r"[^a-z0-9 ]",
        "",
        str(text).lower(),
    ).strip()


def _tokens(text: str) -> Set[str]:
    """Extract meaningful words."""

    return {
        word
        for word in _norm(text).split()
        if len(word) > 2
    }


def _jaccard(
    a: Set[str],
    b: Set[str],
) -> float:
    """Calculate lexical similarity."""

    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)


def _contains_phrase(
    phrase: str,
    source: str,
) -> bool:
    """Check whether a complete normalized phrase occurs in source text.

    Padding both strings with spaces prevents partial word matches.
    """

    needle = _norm(phrase)
    haystack = _norm(source)

    if not needle or not haystack:
        return False

    return f" {needle} " in f" {haystack} "


# --------------------------------------------------------------------------- #
# MCQ validation
# --------------------------------------------------------------------------- #

def _validate_options(
    q: GeneratedQuestion,
) -> Tuple[bool, str]:
    """Validate MCQ options and correct answer."""

    options = [
        tidy(option)
        for option in (q.options or [])
        if option and option.strip()
    ]

    if len(options) != EXPECTED_MCQ_OPTIONS:
        return False, "wrong-option-count"

    normalized = [
        _norm(option)
        for option in options
    ]

    if any(not option for option in normalized):
        return False, "empty-option"

    if len(set(normalized)) != EXPECTED_MCQ_OPTIONS:
        return False, "duplicate-options"

    answer = _norm(q.answer or "")

    if not answer:
        return False, "no-answer"

    if answer not in normalized:
        return False, "answer-missing-from-options"

    # Ensure no option is identical to another after punctuation cleanup.
    return True, ""


# --------------------------------------------------------------------------- #
# Question validity checks
# --------------------------------------------------------------------------- #

def _is_valid(
    q: GeneratedQuestion,
    source_norm: str,
) -> Tuple[bool, str]:
    """Check question structure and source support."""

    text = (q.question or "").strip()

    # Apply type-aware length checks. Fill stems can be shorter because the
    # blank itself is the task; other question types need a complete prompt.
    min_length = 12 if q.type == "fill" else MIN_LEN
    if not (min_length <= len(text) <= MAX_LEN):
        return False, "length"

    # Model artefacts.
    if any(
        pattern.search(text)
        for pattern in _BAD_PATTERNS
    ):
        return False, "artefact"

    # Question must contain enough meaningful words. Fill stems are often
    # compact source sentences, so use a lower threshold for that type.
    minimum_tokens = 3 if q.type == "fill" else 4
    if len(_tokens(text)) < minimum_tokens:
        return False, "too-thin"

    # Every question must have an answer.
    answer = (q.answer or "").strip()

    if not answer:
        return False, "no-answer"

    # Fill-in-the-blank questions.
    if q.type == "fill":

        if "_____" not in text:
            return False, "no-blank"

        if not _contains_phrase(answer, source_norm):
            return False, "unverified-answer"

    # MCQ questions.
    elif q.type == "mcq":

        # Correct answer must be supported by source.
        if not _contains_phrase(answer, source_norm):
            return False, "unverified-answer"

        # Correct answer must not be directly revealed in the stem.
        if _contains_phrase(answer, text):
            return False, "answer-leak"

        valid, reason = _validate_options(q)

        if not valid:
            return False, reason

    return True, ""


# --------------------------------------------------------------------------- #
# Duplicate removal
# --------------------------------------------------------------------------- #

def _remove_exact_and_lexical_duplicates(
    questions: List[GeneratedQuestion],
    report: Dict[str, int],
) -> List[GeneratedQuestion]:
    """Remove exact and highly similar lexical duplicates."""

    kept: List[GeneratedQuestion] = []

    seen_exact: Set[str] = set()
    kept_tokens: List[Set[str]] = []

    for question in questions:

        normalized = _norm(question.question)

        if normalized in seen_exact:
            report["exact-duplicate"] = (
                report.get("exact-duplicate", 0) + 1
            )
            continue

        tokens = _tokens(question.question)

        duplicate = any(
            _jaccard(tokens, previous) >= LEXICAL_DUP_THRESHOLD
            for previous in kept_tokens
        )

        if duplicate:
            report["lexical-duplicate"] = (
                report.get("lexical-duplicate", 0) + 1
            )
            continue

        seen_exact.add(normalized)
        kept_tokens.append(tokens)
        kept.append(question)

    return kept


def _remove_semantic_duplicates(
    questions: List[GeneratedQuestion],
    embedder,
    report: Dict[str, int],
) -> List[GeneratedQuestion]:
    """Remove questions with very high semantic similarity."""

    if embedder is None or len(questions) <= 1:
        return questions

    try:
        embeddings = embedder.encode(
            [q.question for q in questions],
            normalize_embeddings=True,
        )

        similarities = np.asarray(
            embeddings @ embeddings.T
        )

        drop: Set[int] = set()

        for i in range(len(questions)):

            if i in drop:
                continue

            for j in range(i + 1, len(questions)):

                if j in drop:
                    continue

                score = float(similarities[i, j])

                if score >= SEMANTIC_DUP_THRESHOLD:
                    drop.add(j)

        if drop:
            report["semantic-duplicate"] = len(drop)

        return [
            question
            for i, question in enumerate(questions)
            if i not in drop
        ]

    except Exception as exc:
        # Do not fail the entire paper because semantic deduplication failed.
        report["semantic-check-error"] = 1

        return questions


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def refine(
    questions: List[GeneratedQuestion],
    source_text: str,
    embedder=None,
) -> Tuple[List[GeneratedQuestion], Dict[str, int]]:
    """Clean, verify and deduplicate generated questions.

    Returns:
        A tuple containing:
            1. Refined questions.
            2. A report of accepted and rejected drafts.
    """

    report: Dict[str, int] = {
        "drafted": len(questions),
        "kept": 0,
    }

    source_norm = _norm(source_text)

    staged: List[GeneratedQuestion] = []

    # ----------------------------------------------------------------------- #
    # Stage 1: Formatting and validity checks
    # ----------------------------------------------------------------------- #

    for question in questions:

        # Clean question text.
        question.question = finalise(
            question.question,
            is_question=question.type != "fill",
        )

        # Clean answer.
        question.answer = tidy(
            question.answer or ""
        )

        # Clean MCQ options.
        if question.options:

            seen: Set[str] = set()
            cleaned_options: List[str] = []

            for option in question.options:

                cleaned = tidy(option)

                if not cleaned:
                    continue

                normalized = _norm(cleaned)

                if normalized in seen:
                    continue

                seen.add(normalized)
                cleaned_options.append(cleaned)

            question.options = cleaned_options

        # Validate question.
        valid, reason = _is_valid(
            question,
            source_norm,
        )

        if not valid:
            report[reason] = (
                report.get(reason, 0) + 1
            )
            continue

        staged.append(question)

    report["valid-before-deduplication"] = len(staged)

    # ----------------------------------------------------------------------- #
    # Stage 2: Exact and lexical duplicate removal
    # ----------------------------------------------------------------------- #

    kept = _remove_exact_and_lexical_duplicates(
        staged,
        report,
    )

    # ----------------------------------------------------------------------- #
    # Stage 3: Semantic duplicate removal
    # ----------------------------------------------------------------------- #

    kept = _remove_semantic_duplicates(
        kept,
        embedder,
        report,
    )

    # ----------------------------------------------------------------------- #
    # Stage 4: Final report
    # ----------------------------------------------------------------------- #

    report["kept"] = len(kept)

    report["dropped"] = (
        report["drafted"] - report["kept"]
    )

    return kept, report
