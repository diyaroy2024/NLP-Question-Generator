"""Blueprint-driven question paper assembly.

Pipeline
--------
    input text
      -> preprocess.analyse()
      -> KeyBERT + NER + noun phrases
      -> SemanticIndex
      -> T5/BART question generation
      -> Bloom + difficulty + topic + CO tagging
      -> postprocess.refine()
      -> source evidence and syllabus assessment
      -> optional NLLB translation

The pipeline prioritises source-grounded questions and transparent
quality reporting.
"""

from __future__ import annotations

import random
import re
import uuid

from datetime import datetime, timezone
from typing import List, Optional

from .assessment import (
    allocate_marks,
    analyze_paper,
    assess_question_quality,
    assess_paper_question_quality,
    evidence_status,
    source_reference,
)

from .bloom import marks_for

from .nlp import (
    SemanticIndex,
    bloom_question,
    extract_concepts,
    fill_in_the_blank,
    get_bloom_classifier,
    get_embedder,
    translate,
)

from .postprocess import refine
from .preprocess import analyse

from .schemas import (
    GeneratedPaper,
    GeneratedQuestion,
    GenerateRequest,
)


# Generate extra candidates because post-processing may reject weak drafts.
OVERSHOOT = 2.0


# --------------------------------------------------------------------------- #
# Difficulty allocation
# --------------------------------------------------------------------------- #

def _difficulty_bag(mix, count: int) -> List[str]:
    """Create a difficulty list following the requested proportions.

    Uses the largest-remainder method to avoid rounding errors.
    """

    levels = ("easy", "medium", "hard")

    weights = {
        level: max(0, int(getattr(mix, level, 0)))
        for level in levels
    }

    total = sum(weights.values())

    if total == 0:
        weights = {
            "easy": 30,
            "medium": 50,
            "hard": 20,
        }
        total = sum(weights.values())

    exact = {
        level: count * weights[level] / total
        for level in levels
    }

    allocated = {
        level: int(exact[level])
        for level in levels
    }

    remaining = count - sum(allocated.values())

    priority = sorted(
        levels,
        key=lambda level: exact[level] - allocated[level],
        reverse=True,
    )

    for level in priority[:remaining]:
        allocated[level] += 1

    bag: List[str] = []

    for level in levels:
        bag.extend([level] * allocated[level])

    random.shuffle(bag)

    return bag


def _count_distribution(questions, field: str) -> dict:
    """Count how many selected questions belong to each category."""

    distribution = {}

    for question in questions:
        value = getattr(question, field, None)

        if value:
            distribution[value] = distribution.get(value, 0) + 1

    return distribution


# --------------------------------------------------------------------------- #
# Question target extraction
# --------------------------------------------------------------------------- #

def _targets(analysis, concepts: List[str]) -> List[str]:
    """Build unique question targets.

    Priority:
      1. Named entities
      2. KeyBERT concepts
      3. Noun phrases
    """

    ordered: List[str] = []
    seen = set()

    for group in (
        analysis.entities(),
        concepts,
        analysis.noun_phrases(),
    ):
        for target in group:
            if not isinstance(target, str):
                continue

            target = target.strip()
            key = target.casefold()

            # Reject extraction artefacts and overly broad labels that create
            # vague stems such as "Node/System" or simply "Software".
            if "/" in target or re.search(r"\b(node/system|given concept)\b", key):
                continue
            if key in {"software", "system", "node", "resources", "data"}:
                continue

            if key and key not in seen and len(key) > 2:
                seen.add(key)
                ordered.append(target)

    return ordered


# --------------------------------------------------------------------------- #
# MCQ option generation
# --------------------------------------------------------------------------- #


def _make_mcq_options(
    concept: str,
    index: SemanticIndex,
) -> Optional[List[str]]:
    """
    Create four unique MCQ options using extracted source concepts.

    The correct answer is included. Distractors must be distinct
    and should not contain the correct answer.
    """

    correct = (concept or "").strip()

    if not correct:
        return None

    candidate_pool_size = len(getattr(index, 'distractor_concepts', []))
    candidates = index.distractors(
        correct,
        max(12, candidate_pool_size),
    ) or []

    options: List[str] = [correct]
    seen = {correct.casefold()}

    correct_words = set(correct.casefold().split())

    for candidate in candidates:
        if not isinstance(candidate, str):
            continue

        candidate = candidate.strip()

        if not candidate:
            continue

        key = candidate.casefold()
        candidate_words = set(key.split())

        # Reject duplicate options.
        if key in seen:
            continue

        # Reject options containing the correct answer.
        if correct.casefold() in key:
            continue

        if key in correct.casefold():
            continue

        # Reject options that are effectively the same phrase.
        if correct_words == candidate_words:
            continue

        seen.add(key)
        options.append(candidate)

        if len(options) == 4:
            break

    # Reject the MCQ if four distinct options are unavailable.
    if len(options) != 4:
        return None

    random.shuffle(options)

    return options



def _content_terms(value: str) -> set[str]:
    """Return meaningful lexical terms for source sentence retrieval."""
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "what",
        "when", "where", "which", "who", "why", "how", "does",
        "are", "is", "was", "were", "have", "has", "had", "can",
        "could", "should", "would", "into", "about", "their", "them",
        "these", "those", "explain", "describe", "discuss", "define",
        "write", "state", "list", "mention", "outline", "compare",
    }
    return {
        token for token in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", (value or "").casefold())
        if len(token) > 2 and token not in stop
    }


def _answer_and_evidence(
    question: str, concept: str, context: str, source_sentences: List[str], qtype: str
) -> tuple[str, str]:
    """Build a source-grounded answer and retain exact supporting sentences.

    This is deliberately extractive: the project currently has no dedicated
    question-answering model. It does not invent facts or claim a generative QA
    model has verified the answer.
    """
    if qtype != "descriptive":
        return concept.strip(), context.strip()

    query_terms = _content_terms(f"{question} {concept}")
    candidates = []
    seen = set()
    for sentence in [context, *source_sentences]:
        sentence = " ".join((sentence or "").split()).strip()
        key = sentence.casefold()
        if len(sentence) < 35 or key in seen:
            continue
        seen.add(key)
        terms = _content_terms(sentence)
        if not terms:
            continue
        overlap = len(query_terms & terms)
        # Prefer sentences that mention the target and contain explanatory detail.
        concept_hit = 2 if concept.casefold() in key else 0
        score = (overlap / max(1, len(query_terms))) + concept_hit + min(len(terms), 35) / 1000
        if overlap or concept_hit:
            candidates.append((score, sentence))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = [sentence for _, sentence in candidates[:4]]
    if not chosen and context.strip():
        chosen = [" ".join(context.split())]

    # Keep answer readable while preserving source statements verbatim.
    evidence = " ".join(chosen).strip()
    answer = evidence
    return answer, evidence


# --------------------------------------------------------------------------- #
# Main question paper generation
# --------------------------------------------------------------------------- #

def build_paper(req: GenerateRequest) -> GeneratedPaper:
    """Generate a question paper from the supplied source material."""

    cfg = req.config
    text = req.text.strip()

    if not text:
        raise ValueError("Source text is empty.")

    # ----------------------------------------------------------------------- #
    # Stage 1: Preprocessing
    # ----------------------------------------------------------------------- #

    analysis = analyse(text)

    if not analysis.clean_text.strip():
        raise ValueError(
            "No usable text was extracted from the source."
        )

    # ----------------------------------------------------------------------- #
    # Stage 2: Information extraction
    # ----------------------------------------------------------------------- #

    concepts = extract_concepts(
        analysis.clean_text,
        top_n=30,
    ) or []

    targets = _targets(
        analysis,
        concepts,
    )

    sentences = (
        analysis.important_sentences(60)
        or analysis.texts
    )

    if not sentences:
        raise ValueError(
            "No usable source sentences were found."
        )

    # ----------------------------------------------------------------------- #
    # Stage 3: Semantic indexing
    # ----------------------------------------------------------------------- #

    index = SemanticIndex(
        sentences,
        targets,
        cfg.topicHint,
        distractor_concepts=concepts,
    )

    classifier = get_bloom_classifier()

    # Estimate how frequently each topic appears in the source.
    source_topic_weights = {}

    for concept in concepts:
        topic, _ = index.topic_for(concept)

        if topic:
            source_topic_weights[topic] = (
                source_topic_weights.get(topic, 0) + 1
            )

    # ----------------------------------------------------------------------- #
    # Stage 4: Generation blueprint
    # ----------------------------------------------------------------------- #

    target_count = cfg.questionCount

    draft_count = max(
        int(target_count * OVERSHOOT) + 2,
        target_count * 10,
    )

    difficulty_bag = _difficulty_bag(
        cfg.difficultyMix,
        draft_count,
    )

    types = cfg.types or [
        "mcq",
        "fill",
        "descriptive",
    ]

    levels = cfg.bloomLevels or [
        "remember",
        "understand",
        "apply",
    ]

    # Plan marks before generation so each candidate has the correct format.
    wanted = _difficulty_bag(cfg.difficultyMix, target_count)

    if cfg.marksPerQuestion:
        planned_marks = list(cfg.marksPerQuestion)
    else:
        planned_slots = [
            GeneratedQuestion(
                id=f"planned-{position}",
                type="descriptive",
                bloom="understand",
                difficulty=wanted_level,
                marks=1,
                question="Planned question slot",
                answer="",
            )
            for position, wanted_level in enumerate(wanted)
        ]
        allocate_marks(planned_slots, cfg.totalMarks)
        planned_marks = [slot.marks for slot in planned_slots]

    drafts: List[GeneratedQuestion] = []

    context_rejected = 0
    mcq_rejected = 0
    empty_stem_rejected = 0
    generation_attempts = 0

    # Cache retrieved context so the same concept does not need
    # to be semantically searched repeatedly.
    context_cache = {}

    # ----------------------------------------------------------------------- #
    # Stage 5: Question generation
    # ----------------------------------------------------------------------- #

    for i in range(draft_count):

        generation_attempts += 1

        concept = targets[i % len(targets)]

        # Retrieve the best source sentence.
        if concept not in context_cache:
            context_cache[concept] = index.context_for(concept)

        context = context_cache[concept]

        # Reject weak or irrelevant source context.
        if not context:
            context_rejected += 1
            continue

        slot_position = i % target_count
        target_mark = (
            planned_marks[slot_position]
            if slot_position < len(planned_marks)
            else 1
        )
        desired_type = types[slot_position % len(types)]
        qtype = "descriptive" if target_mark >= 3 else desired_type

        configured_level = levels[slot_position % len(levels)]
        higher_order_levels = [
            level for level in levels
            if level in {"apply", "analyze", "evaluate", "create"}
        ]
        if target_mark >= 3 and higher_order_levels:
            requested_level = higher_order_levels[
                (i // target_count) % len(higher_order_levels)
            ]
        else:
            requested_level = configured_level

        # ------------------------------------------------------------------- #
        # Fill-in-the-blank questions
        # ------------------------------------------------------------------- #

        if qtype == "fill":

            stem = fill_in_the_blank(
                context,
                concept,
            )

            answer = concept
            options = None

            # Fill-in-the-blank questions test recall.
            actual_bloom_level = "remember"

        # ------------------------------------------------------------------- #
        # Multiple-choice questions
        # ------------------------------------------------------------------- #

        elif qtype == "mcq":

            # MCQ stem and options must test the same answer. A source-cloze
            # stem avoids the previous mismatch where a generated question
            # asked about one fact while the options contained unrelated
            # extracted concepts.
            match = re.search(re.escape(concept), context, re.IGNORECASE)
            if match:
                statement = (
                    context[:match.start()] + "_____" + context[match.end():]
                ).strip()
                stem = f'Complete the source-based statement: â€œ{statement.rstrip(" .?!")}.â€'
            else:
                stem = f"Which term is identified in the source as {context.rstrip('.?!')}?"
            options = _make_mcq_options(
                concept,
                index,
            )

            # Do not create an MCQ with repeated or insufficient options.
            if options is None:
                mcq_rejected += 1
                continue

            answer = concept

        # ------------------------------------------------------------------- #
        # Descriptive questions
        # ------------------------------------------------------------------- #

        else:

            stem = bloom_question(
                concept,
                context,
                requested_level,
                "descriptive",
            )

            if target_mark >= 8:
                stem = (
                    f"Analyze {concept} as presented in the source material. "
                    "Explain its key components, describe how they relate to one another, "
                    "and evaluate its significance using the examples or applications "
                    "provided in the text."
                )

            options = None

            answer, context = _answer_and_evidence(
                stem, concept, context, sentences, "descriptive"
            )

        if not isinstance(stem, str) or not stem.strip():
            empty_stem_rejected += 1
            continue

        stem = stem.strip()

        # ------------------------------------------------------------------- #
        # Stage 6: Bloom classification and difficulty
        # ------------------------------------------------------------------- #

        if qtype == "fill":
            bloom = actual_bloom_level
        else:
            bloom = classifier.classify(stem)
        # Difficulty is assigned from the requested blueprint.
        # Bloom classification and difficulty are separate properties.
        difficulty = difficulty_bag[i]

        # Determine topic and course outcome.
        topic, unit = index.topic_for(
            f"{concept}. {stem}"
        )

        drafts.append(
            GeneratedQuestion(
                id=str(uuid.uuid4()),
                type=qtype,
                bloom=bloom,
                difficulty=difficulty,
                marks=target_mark,
                question=stem,
                options=options,
                answer=answer,
                keywords=[concept],
                topic=topic,
                co=f"CO{unit + 1}",
                sourceEvidence=context,
            )
        )

    # ----------------------------------------------------------------------- #
    # Stage 7: Post-processing
    # ----------------------------------------------------------------------- #

    try:
        embedder = get_embedder()
    except Exception:
        embedder = None

    kept, report = refine(
        drafts,
        analysis.clean_text,
        embedder=embedder,
    )

    # Add generation diagnostics to the quality report.
    report["generationAttempts"] = generation_attempts
    report["contextRejected"] = context_rejected
    report["mcqRejected"] = mcq_rejected
    report["emptyStemRejected"] = empty_stem_rejected
    report["generatedBeforeRefinement"] = len(drafts)
    report["keptAfterRefinement"] = len(kept)

    # ----------------------------------------------------------------------- #
    # Stage 8: Select questions according to difficulty blueprint
    # ----------------------------------------------------------------------- #

    selected: List[GeneratedQuestion] = []
    pool = list(kept)

    exact_matches = 0
    fallback_matches = 0

    # Prefer candidates whose wording and response format suit the
    # marks planned for that position, while retaining the requested
    # difficulty distribution.
    if cfg.marksPerQuestion:
        planned_marks = list(cfg.marksPerQuestion)
    else:
        # Mirror the final marks allocator for the planned difficulty mix,
        # so candidate selection is judged against the marks it is likely
        # to receive rather than a simple paper-wide average.
        planned_slots = [
            GeneratedQuestion(
                id=f"planned-{position}",
                type="descriptive",
                bloom="understand",
                difficulty=wanted_level,
                marks=1,
                question="Planned question slot",
                answer="",
            )
            for position, wanted_level in enumerate(wanted)
        ]
        allocate_marks(planned_slots, cfg.totalMarks)
        planned_marks = [slot.marks for slot in planned_slots]

    selection_rejections = {"marks_or_wording": 0, "unsupported_evidence": 0}
    selected_slot_marks = []

    type_fallbacks = 0
    bloom_fallbacks = 0
    selected_type_matches = 0
    selected_bloom_matches = 0

    for position, level in enumerate(wanted):
        target_mark = planned_marks[position] if position < len(planned_marks) else 1
        desired_type = types[position % len(types)]
        desired_bloom = levels[position % len(levels)]

        # Keep requested difficulty first, while preferring the configured
        # question type and Bloom level for each slot. If the source cannot
        # support the exact combination, fall back without fabricating content.
        same_difficulty = [q for q in pool if q.difficulty == level]
        other_difficulties = [q for q in pool if q.difficulty != level]
        ordered_groups = [same_difficulty, other_difficulties]
        match = None
        matched_exact_difficulty = False
        match_type = False
        match_bloom = False

        for group_index, candidates in enumerate(ordered_groups):
            valid_candidates = []
            for question in candidates:
                mark_adjusted = question.model_copy(update={"marks": target_mark})
                quality = assess_question_quality(mark_adjusted)
                evidence_result, _ = evidence_status(
                    question, question.sourceEvidence or "", embedder
                )
                if evidence_result == "unsupported":
                    selection_rejections["unsupported_evidence"] += 1
                    continue
                if quality["status"] != "pass":
                    selection_rejections["marks_or_wording"] += 1
                    continue
                valid_candidates.append((question, quality["score"]))

            if valid_candidates:
                chosen, _ = max(
                    valid_candidates,
                    key=lambda item: (
                        item[0].type == desired_type,
                        item[0].bloom == desired_bloom,
                        item[1],
                    ),
                )
                match = chosen
                matched_exact_difficulty = group_index == 0
                match_type = match.type == desired_type
                match_bloom = match.bloom == desired_bloom
                break

        if match is None:
            continue

        if match_type:
            selected_type_matches += 1
        else:
            type_fallbacks += 1
        if match_bloom:
            selected_bloom_matches += 1
        else:
            bloom_fallbacks += 1

        if matched_exact_difficulty:
            exact_matches += 1
        else:
            fallback_matches += 1

        pool.remove(match)
        match.marks = target_mark
        selected.append(match)
        selected_slot_marks.append(target_mark)

    report["selectionRejectedMarksOrWording"] = selection_rejections["marks_or_wording"]
    report["selectionRejectedUnsupportedEvidence"] = selection_rejections["unsupported_evidence"]
    report["selectedTypeMatches"] = selected_type_matches
    report["questionTypeFallbacks"] = type_fallbacks
    report["selectedBloomMatches"] = selected_bloom_matches
    report["bloomLevelFallbacks"] = bloom_fallbacks
    report["selectedSlotMarks"] = selected_slot_marks
    report["unallocatedMarks"] = max(0, cfg.totalMarks - sum(selected_slot_marks))

    # Record selection quality and any difficulty mismatch.
    report["final"] = len(selected)
    report["requested"] = target_count

    report["questionCountShortfall"] = max(
        0,
        target_count - len(selected),
    )

    report["exactDifficultyMatches"] = exact_matches
    report["difficultyFallbacks"] = fallback_matches

    report["requestedDifficultyDistribution"] = {
        level: wanted.count(level)
        for level in ("easy", "medium", "hard")
    }

    report["actualDifficultyDistribution"] = (
        _count_distribution(selected, "difficulty")
    )

    report["actualQuestionTypeDistribution"] = (
        _count_distribution(selected, "type")
    )

    report["actualBloomDistribution"] = (
        _count_distribution(selected, "bloom")
    )

    # ----------------------------------------------------------------------- #
    # Stage 9: Marks allocation
    # ----------------------------------------------------------------------- #

    if selected:
        # Marks were assigned against the original planned slots during
        # selection. Do not redistribute the full paper total over a short
        # paper: that would make a 3-question result falsely appear to carry
        # all 35 requested marks.
        report["allocatedMarks"] = sum(question.marks for question in selected)
        report["unallocatedMarks"] = max(
            0, cfg.totalMarks - report["allocatedMarks"]
        )
        if len(selected) < target_count:
            report["marksAllocationWarning"] = (
                f"Only {len(selected)} of {target_count} requested questions "
                f"were selected. {report['unallocatedMarks']} marks remain "
                "unallocated; the original planned marks were preserved."
            )

    else:
        report["marksAllocationWarning"] = (
            "No valid questions were selected. Marks could not be allocated."
        )

    # ----------------------------------------------------------------------- #
    # Stage 10: Source evidence and references
    # ----------------------------------------------------------------------- #

    for question in selected:

        evidence = question.sourceEvidence or ""

        question.sourceReference = source_reference(
            evidence,
            req.text,
            req.sourceName,
            req.sourcePages,
        )

        (
            question.evidenceStatus,
            question.evidenceWarning,
        ) = evidence_status(
            question,
            evidence,
            embedder,
        )

    # Assess quality after evidence verification so unsupported or partial
    # answers cannot receive a clean pass in the final report.
    report["questionQuality"] = assess_paper_question_quality(selected)

    # ----------------------------------------------------------------------- #
    # Stage 11: Syllabus and blueprint assessment
    # ----------------------------------------------------------------------- #

    coverage_report = analyze_paper(
        selected,
        cfg,
        source_topic_weights,
    )

    # ----------------------------------------------------------------------- #
    # Stage 12: Translation
    # ----------------------------------------------------------------------- #

    # Verify source evidence in English first.
    # Translation happens only after evidence assessment.

    for question in selected:

        question.question = translate(
            question.question,
            cfg.language,
        )

        if question.options:
            question.options = [
                translate(option, cfg.language)
                for option in question.options
            ]

        question.answer = translate(
            question.answer,
            cfg.language,
        )

    # ----------------------------------------------------------------------- #
    # Stage 13: Return generated paper
    # ----------------------------------------------------------------------- #

    return GeneratedPaper(
        id=str(uuid.uuid4()),
        title=req.title or "Untitled Paper",
        createdAt=datetime.now(timezone.utc).isoformat(),
        config=cfg,
        questions=selected,
        sourcePreview=analysis.clean_text[:240],
        qualityReport=report,
        coverageReport=coverage_report,
    )
