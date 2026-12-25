
"""Syllabus coverage, blueprint checks, and question source provenance."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .schemas import GeneratedQuestion, PaperConfig, SourcePage


DIFFICULTIES = ("easy", "medium", "hard")

_MARK_WEIGHTS = {
    "easy": 1,
    "medium": 3,
    "hard": 5,
}


def allocate_marks(
    questions: Sequence[GeneratedQuestion],
    total_marks: int,
    marks_per_question: Optional[Sequence[int]] = None,
) -> None:
    """Allocate marks while preserving explicitly supplied marks.

    Any questions without explicitly supplied marks receive at least one mark.
    Remaining marks are distributed according to question difficulty.
    """

    if not questions:
        return

    fixed_marks = list(marks_per_question or [])
    remaining_questions = []
    fixed_total = 0

    # Preserve explicitly supplied marks.
    for index, question in enumerate(questions):
        if index < len(fixed_marks):
            marks = max(1, int(fixed_marks[index]))
            question.marks = marks
            fixed_total += marks
        else:
            remaining_questions.append(question)

    if not remaining_questions:
        return

    remaining_budget = total_marks - fixed_total

    # At least one mark per remaining question.
    base_marks = 1
    extra_budget = max(
        0,
        remaining_budget - len(remaining_questions),
    )

    weights = [
        _MARK_WEIGHTS.get(
            str(getattr(question.difficulty, "value", question.difficulty)).lower(),
            3,
        )
        for question in remaining_questions
    ]

    weight_total = sum(weights) or len(weights)

    quotas = [
        extra_budget * weight / weight_total
        for weight in weights
    ]

    extras = [int(quota) for quota in quotas]

    leftover = extra_budget - sum(extras)

    priority = sorted(
        range(len(remaining_questions)),
        key=lambda index: (
            quotas[index] - extras[index],
            weights[index],
        ),
        reverse=True,
    )

    for index in priority[:leftover]:
        extras[index] += 1

    for question, extra in zip(remaining_questions, extras):
        question.marks = base_marks + extra




# --------------------------------------------------------------------------- #
# Question wording and marks suitability
# --------------------------------------------------------------------------- #

_HIGHER_ORDER_TASKS = re.compile(
    r"\b(analy[sz]e|compare|contrast|differentiate|examine|evaluate|assess|"
    r"justify|critique|design|develop|formulate|propose|construct|apply|"
    r"implement|calculate|solve|demonstrate|illustrate)\b",
    re.IGNORECASE,
)
_SCOPE_CUES = re.compile(
    r"\b(steps?|stages?|components?|factors?|criteria|advantages?|limitations?|"
    r"strengths?|weaknesses|impacts?|effects?|outcomes?|relationships?|"
    r"interactions?|examples?|evidence|trade[- ]?offs?|"
    r"characteristics?|features?|principles?|methods?|approaches?|"
    r"differences?|similarities?|applications?|roles?)\b",
    re.IGNORECASE,
)
_RECALL_ONLY = re.compile(
    r"^\s*(what is|what are|define|state|list|name|identify|who is|when did|"
    r"which term|which of the following)\b",
    re.IGNORECASE,
)
_NUMBERED_SOURCE_ITEM = re.compile(
    r"(?:^|[\s“\"(])\d{1,2}\s*[.)]\s+(?:discuss|explain|illustrate|"
    r"describe|elaborate|define|state|list|what|how|why)\b",
    re.IGNORECASE,
)
_GENERIC_STEMS = (
    "explain the role of",
    "describe the specific functions or relationships stated in the source",
    "using the process involving",
    "using the process described in the source",
    "the process or principle described for",
    "which term is identified in the source as",
    "complete the source-based statement",
    "using the concept described",
    "explain how you would carry it out in a practical situation",
)


def question_structure_issues(question: GeneratedQuestion) -> list[str]:
    """Catch malformed stems and invalid response formats before selection."""
    stem = re.sub(r"\s+", " ", question.question or "").strip()
    issues: list[str] = []
    if not stem:
        return ["Question stem is empty."]
    if _NUMBERED_SOURCE_ITEM.search(stem):
        issues.append("Question contains a numbered source question or copied list item.")
    if stem.count("?") > 1:
        issues.append("Question contains multiple question prompts instead of one focused task.")
    if re.search(r"\b(?:_____|\.{3,})\s*[\"”]?\s*\?", stem) and question.type != "fill":
        issues.append("Question contains a fill-in-the-blank marker but is not a fill-in-the-blank question.")
    if any(phrase in stem.casefold() for phrase in _GENERIC_STEMS):
        issues.append("Question uses a generic template instead of a specific, assessable source concept.")
    if question.type == "mcq":
        options = [str(option).strip() for option in (question.options or []) if str(option).strip()]
        normalized = [re.sub(r"\s+", " ", option).casefold() for option in options]
        if len(options) < 3:
            issues.append("MCQ must contain at least three non-empty answer options.")
        if len(set(normalized)) != len(normalized):
            issues.append("MCQ contains duplicate answer options.")
        if question.answer and not any(
            re.sub(r"\s+", " ", str(option)).casefold() ==
            re.sub(r"\s+", " ", question.answer).casefold()
            for option in options
        ):
            issues.append("Correct answer is not present as an MCQ option.")
    elif question.options:
        issues.append("Non-MCQ question unexpectedly contains answer options.")
    return issues


def assess_question_quality(question: GeneratedQuestion) -> dict:
    """Rule-based screening of structure, marks, task scope, and evidence."""
    stem = re.sub(r"\s+", " ", question.question or "").strip()
    marks = int(question.marks or 1)
    qtype = question.type
    bloom = question.bloom
    words = re.findall(r"\b[\w'-]+\b", stem)
    issues = question_structure_issues(question)
    strengths = []

    recall_only = bool(_RECALL_ONLY.search(stem))
    higher_task = bool(_HIGHER_ORDER_TASKS.search(stem))
    scope = bool(_SCOPE_CUES.search(stem))

    if bloom == "create" and not re.search(
        r"\b(design|develop|formulate|propose|construct|create)\b", stem, re.I
    ):
        issues.append("Bloom level is create, but the question does not ask the student to design or construct something.")
    if bloom in {"apply", "analyze", "evaluate", "create"} and recall_only:
        issues.append("Bloom level is higher-order, but the question wording asks only for recall.")

    if marks >= 8:
        if qtype != "descriptive":
            issues.append("Questions worth 8 or more marks should be descriptive, not MCQ or fill-in-the-blank.")
        if recall_only or not higher_task:
            issues.append("High-mark question asks for recall or lacks an analytical, applied, evaluative, or design task.")
        if not scope:
            issues.append("High-mark question does not specify enough answer scope, such as components, criteria, steps, or impacts.")
        if len(words) < 14:
            issues.append("High-mark question is too brief for the expected depth.")
    elif marks >= 5:
        if qtype != "descriptive":
            issues.append("A 5–7 mark question should normally use a descriptive response.")
        if recall_only or not (higher_task or bloom in {"apply", "analyze", "evaluate", "create"}):
            issues.append("Question wording does not indicate enough cognitive demand for 5–7 marks.")
        if not scope:
            issues.append("A 5–7 mark question must specify a clear response scope, such as characteristics, components, steps, or comparison criteria.")
        if len(words) < 12:
            issues.append("Question gives too little direction for a 5–7 mark answer.")
    elif marks >= 3 and recall_only:
        issues.append("A 3–4 mark question should ask for more than a one-line definition or recall.")
    elif marks <= 2:
        strengths.append("Concise wording can be appropriate for a 1–2 mark response.")

    if question.difficulty == "hard" and recall_only:
        issues.append("Difficulty is marked hard, but the question only tests direct recall.")

    if qtype in {"mcq", "fill"} and marks > 2:
        issues.append("MCQ and fill-in-the-blank formats are unsuitable for more than 2 marks under this assessment blueprint.")

    # Evidence status is assigned by the generator before the final report.
    evidence_status_value = getattr(question, "evidenceStatus", None)
    if evidence_status_value == "unsupported":
        issues.append("The expected answer is not verified by the cited source evidence.")
    elif evidence_status_value == "partial":
        issues.append("The cited source evidence only partially supports the expected answer.")

    if higher_task:
        strengths.append("Question contains an action requiring more than simple recall.")
    if scope:
        strengths.append("Question signals a defined response scope.")

    issues = list(dict.fromkeys(issues))
    score = max(0, min(100, 100 - 25 * len(issues)))
    return {
        "score": score,
        "status": "needs_review" if issues else "pass",
        "marks": marks,
        "type": qtype,
        "bloom": bloom,
        "wordCount": len(words),
        "issues": issues,
        "strengths": strengths,
    }


def assess_paper_question_quality(questions: Sequence[GeneratedQuestion]) -> dict:
    """Summarise quality checks for the final selected paper."""
    rows = []
    for index, question in enumerate(questions, start=1):
        result = assess_question_quality(question)
        rows.append({"questionNumber": index, "question": question.question, **result})
    flagged = [row for row in rows if row["status"] != "pass"]
    return {
        "checkedQuestionCount": len(rows),
        "passedQuestionCount": len(rows) - len(flagged),
        "needsReviewCount": len(flagged),
        "allQuestionsPassed": bool(rows) and not flagged,
        "questions": rows,
        "note": (
            "Rule-based screening of question structure, source evidence, response format, "
            "cognitive demand, scope, and marks. Teacher review is still required."
        ),
    }


def _normal(text: str) -> str:
    """Normalize text for case-insensitive comparison."""
    return re.sub(
        r"\s+",
        " ",
        text or "",
    ).casefold().strip()


def _tokens(text: str) -> set[str]:
    """Extract meaningful tokens from text."""
    return {
        word
        for word in re.findall(
            r"[\w'-]+",
            _normal(text),
        )
        if len(word) > 2
    }


def evidence_status(
    question: GeneratedQuestion,
    evidence: str,
    embedder=None,
) -> Tuple[str, Optional[str]]:
    """Check whether the expected answer is supported by source evidence."""

    if not evidence or not evidence.strip():
        return (
            "unsupported",
            "No supporting sentence was found in the source material.",
        )

    source = _normal(evidence)
    answer = _normal(question.answer or "")

    keywords = [
        _normal(word)
        for word in (question.keywords or [])
        if word and word.strip()
    ]

    # Direct answer match.
    if answer and (answer in source or source in answer):
        return "direct", None

    # MCQ and fill-in-the-blank keyword verification.
    if question.type != "descriptive":
        if any(word in source for word in keywords):
            return "direct", None

    # Partial token overlap.
    answer_terms = _tokens(question.answer or "")

    for keyword in keywords:
        answer_terms.update(_tokens(keyword))

    source_terms = _tokens(evidence)

    if answer_terms:
        overlap = len(answer_terms & source_terms) / len(answer_terms)

        if overlap >= 0.35:
            return (
                "partial",
                "Some answer terms appear in the cited sentence, "
                "but the full answer needs review.",
            )

    # Semantic similarity fallback.
    if embedder is not None:
        try:
            vectors = embedder.encode(
                [
                    f"{question.question} {question.answer}",
                    evidence,
                ],
                normalize_embeddings=True,
            )

            similarity = float(vectors[0] @ vectors[1])

            if similarity >= 0.55:
                return (
                    "partial",
                    "The sentence is related, but it does not directly "
                    "establish the full answer.",
                )

        except Exception:
            pass

    return (
        "unsupported",
        "The answer could not be verified from the cited source sentence. "
        "Review this question.",
    )


def source_reference(
    evidence: str,
    source_text: str,
    source_name: Optional[str] = None,
    source_pages: Optional[Sequence[SourcePage]] = None,
) -> str:
    """Locate one or more exact evidence sentences in PDF pages/sections."""
    prefix = f"{source_name} · " if source_name else ""
    snippets = [
        part.strip() for part in re.split(r"(?<=[.!?])\s+", evidence or "")
        if len(part.strip()) >= 25
    ]

    if source_pages and snippets:
        matched_pages = []
        for page in source_pages:
            page_text = _normal(page.text)
            if any(_normal(snippet) in page_text for snippet in snippets):
                matched_pages.append(page.page)
        if matched_pages:
            page_list = ", ".join(str(number) for number in sorted(set(matched_pages)))
            return f"{prefix}PDF page{'s' if len(set(matched_pages)) > 1 else ''} {page_list}"

    paragraphs = [
        part.strip() for part in re.split(r"\n\s*\n", source_text or "")
        if part.strip()
    ]
    needle = _normal(evidence)
    if needle:
        for index, paragraph in enumerate(paragraphs):
            if needle in _normal(paragraph):
                for heading in reversed(paragraphs[:index]):
                    if _looks_like_heading(heading):
                        return f"{prefix}Section: {heading[:80]}"
                return f"{prefix}Paragraph {index + 1}"

        # Evidence can comprise multiple exact source sentences. Match any
        # sentence and report only a grounded section/paragraph fallback.
        for index, paragraph in enumerate(paragraphs):
            if any(_normal(snippet) in _normal(paragraph) for snippet in snippets):
                for heading in reversed(paragraphs[:index]):
                    if _looks_like_heading(heading):
                        return f"{prefix}Section: {heading[:80]}"
                return f"{prefix}Paragraph {index + 1}"

    return f"{prefix}Source material".strip()


def _looks_like_heading(value: str) -> bool:
    """Determine whether a paragraph looks like a section heading."""

    text = value.strip()
    words = text.split()

    if (
        not text
        or len(text) > 90
        or len(words) > 12
        or text.endswith((".", "?", "!", ";", ","))
    ):
        return False

    numbered_heading = re.match(
        r"^\d+(?:\.\d+)*\s+",
        text,
    )

    return bool(
        numbered_heading
        or text.isupper()
        or (
            text[0].isupper()
            and len(words) <= 8
        )
    )


def analyze_paper(
    questions: Sequence[GeneratedQuestion],
    config: PaperConfig,
    source_topic_weights: Dict[str, float],
) -> dict:
    """Compare generated questions with source topics and the requested blueprint."""

    # ------------------------------------------------------------- #
    # 1. Source topic coverage
    # ------------------------------------------------------------- #

    weights = {
        name.strip(): max(0.0, float(weight))
        for name, weight in source_topic_weights.items()
        if name and name.strip()
    }

    if not weights:
        for question in questions:
            if question.topic:
                weights.setdefault(question.topic, 1.0)

    source_total = sum(weights.values()) or 1.0

    topic_counts = {
        name.casefold(): 0
        for name in weights
    }

    topic_marks = {
        name.casefold(): 0
        for name in weights
    }

    for question in questions:
        if question.topic:
            key = question.topic.casefold()

            if key in topic_counts:
                topic_counts[key] += 1
                topic_marks[key] += question.marks

    question_total = len(questions)

    topic_rows = []
    missing_topics = []
    overrepresented = []

    covered_weight = 0.0

    for name, weight in weights.items():

        key = name.casefold()

        count = topic_counts[key]

        source_share = weight / source_total

        paper_share = (
            count / question_total
            if question_total
            else 0.0
        )

        row = {
            "topic": name,
            "questionCount": count,
            "marks": topic_marks[key],
            "sourceSharePercent": round(
                source_share * 100,
                1,
            ),
            "paperSharePercent": round(
                paper_share * 100,
                1,
            ),
        }

        if count:
            topic_rows.append(row)
            covered_weight += weight

            threshold = max(
                source_share * 1.5,
                source_share + 0.15,
            )

            if count >= 2 and paper_share > threshold:
                overrepresented.append(row)

        else:
            missing_topics.append(name)

    coverage_percent = round(
        covered_weight / source_total * 100,
        1,
    )

    # ------------------------------------------------------------- #
    # 2. Difficulty distribution
    # ------------------------------------------------------------- #

    actual_mix = {
        level: round(
            sum(
                1
                for question in questions
                if question.difficulty == level
            ) / question_total * 100,
            1,
        )
        if question_total
        else 0.0
        for level in DIFFICULTIES
    }

    requested_total = sum(
        getattr(config.difficultyMix, level)
        for level in DIFFICULTIES
    )

    requested_mix = {
        level: round(
            getattr(config.difficultyMix, level)
            / (requested_total or 1)
            * 100,
            1,
        )
        for level in DIFFICULTIES
    }

    rounding_tolerance = 10.0

    balanced = all(
        abs(actual_mix[level] - requested_mix[level])
        <= rounding_tolerance
        for level in DIFFICULTIES
    )

    # ------------------------------------------------------------- #
    # 3. Bloom level and question type coverage
    # ------------------------------------------------------------- #

    requested_bloom = list(
        config.bloomLevels or [
            "remember",
            "understand",
            "apply",
        ]
    )

    actual_bloom = {
        question.bloom
        for question in questions
    }

    missing_bloom = [
        level
        for level in requested_bloom
        if level not in actual_bloom
    ]

    requested_types = list(
        config.types or [
            "mcq",
            "fill",
            "descriptive",
        ]
    )

    actual_types = {
        question.type
        for question in questions
    }

    missing_types = [
        kind
        for kind in requested_types
        if kind not in actual_types
    ]

    # ------------------------------------------------------------- #
    # 4. Marks and question count validation
    # ------------------------------------------------------------- #

    actual_marks = sum(
        question.marks
        for question in questions
    )

    marks_match = actual_marks == config.totalMarks

    count_match = len(questions) == config.questionCount

    # ------------------------------------------------------------- #
    # 5. Blueprint issue reporting
    # ------------------------------------------------------------- #

    issues = []

    if not marks_match:
        issues.append(
            f"The paper totals {actual_marks} marks; "
            f"the requested total is {config.totalMarks}."
        )

    if not count_match:
        issues.append(
            f"The paper contains {len(questions)} questions; "
            f"{config.questionCount} were requested."
        )

    if missing_bloom:
        issues.append(
            "Requested Bloom levels missing: "
            + ", ".join(missing_bloom)
            + "."
        )

    if missing_types:
        issues.append(
            "Requested question types missing: "
            + ", ".join(missing_types)
            + "."
        )

    if not balanced:
        issues.append(
            "The generated difficulty mix differs from "
            "the requested proportions."
        )

    # ------------------------------------------------------------- #
    # 6. Final assessment report
    # ------------------------------------------------------------- #

    return {
        "topicsCovered": topic_rows,

        "importantTopicsMissing": missing_topics,

        "overrepresentedTopics": overrepresented,

        "syllabusCoveragePercent": coverage_percent,

        "coverageNote": (
            "Estimated from extracted topic clusters and question tags; "
            "review the source and missing topics before approving the paper."
        ),

        "difficultyBalance": {
            "requestedPercent": requested_mix,
            "actualPercent": actual_mix,
            "balanced": balanced,
        },

        "blueprint": {
            "requestedQuestionCount": config.questionCount,
            "actualQuestionCount": len(questions),
            "questionCountMatch": count_match,

            "requestedTotalMarks": config.totalMarks,
            "actualTotalMarks": actual_marks,
            "totalMarksMatch": marks_match,

            "requestedBloomLevels": requested_bloom,

            "coveredBloomLevels": [
                level
                for level in requested_bloom
                if level in actual_bloom
            ],

            "missingBloomLevels": missing_bloom,

            "requestedQuestionTypes": requested_types,

            "coveredQuestionTypes": [
                kind
                for kind in requested_types
                if kind in actual_types
            ],

            "missingQuestionTypes": missing_types,

            "satisfied": not issues,
            "issues": issues,
        },
    }
