
"""Preprocessing + Information Extraction modules (data-flow diagram stages 2-3).

Pipeline:
    raw text
      -> cleaning / normalisation
      -> tokenization + sentence segmentation
      -> stop-word removal
      -> POS tagging
      -> dependency parsing (subject/object of each sentence)
      -> Named Entity Recognition (NER)
      -> important-sentence scoring

The output (DocumentAnalysis) is consumed by the generator so that questions
target real entities and syntactic heads instead of arbitrary keywords.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from .nlp import get_spacy, split_sentences


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Minimal English stop-word list used when spaCy is unavailable.
STOP_WORDS: Set[str] = set(
    """
    a an the and or but if then than that this these those of to in on at by
    for from with as is are was were be been being it its their our your we
    you they he she i not no so which who whom whose what where when why how
    can could should would may might must will shall do does did have has had
    there here also such very more most other some any each
    """.split()
)


# Entity labels that make good question targets in academic material.
USEFUL_ENTS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LANGUAGE",
    "DATE",
    "PERCENT",
    "MONEY",
    "QUANTITY",
    "NORP",
    "FAC",
    "MISC",
}


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class SentenceInfo:
    """Information extracted from an individual sentence."""

    text: str

    tokens: List[str] = field(default_factory=list)

    # Stop-word-removed tokens.
    content_tokens: List[str] = field(default_factory=list)

    # (token, POS tag)
    pos: List[Tuple[str, str]] = field(default_factory=list)

    # (entity text, entity label)
    entities: List[Tuple[str, str]] = field(default_factory=list)

    noun_chunks: List[str] = field(default_factory=list)

    subject: str = ""

    root_verb: str = ""

    obj: str = ""

    score: float = 0.0


@dataclass
class DocumentAnalysis:
    """Stores the complete analysis of a source document."""

    clean_text: str

    sentences: List[SentenceInfo]

    @property
    def texts(self) -> List[str]:
        """Return the original text of all extracted sentences."""

        return [sentence.text for sentence in self.sentences]

    def important_sentences(self, k: int = 40) -> List[str]:
        """Return the highest-scoring sentences."""

        ranked = sorted(
            self.sentences,
            key=lambda sentence: sentence.score,
            reverse=True,
        )

        return [
            sentence.text
            for sentence in ranked[:k]
        ]

    def entities(self) -> List[str]:
        """Return unique useful named entities."""

        seen: Dict[str, None] = {}

        for sentence in self.sentences:

            for entity_text, label in sentence.entities:

                cleaned = entity_text.strip()

                if (
                    label in USEFUL_ENTS
                    and len(cleaned) > 2
                ):
                    seen.setdefault(cleaned, None)

        return list(seen)

    def noun_phrases(self) -> List[str]:
        """Return unique noun phrases without common stop words."""

        seen: Dict[str, None] = {}

        for sentence in self.sentences:

            for noun_phrase in sentence.noun_chunks:

                cleaned = " ".join(
                    word
                    for word in noun_phrase.split()
                    if word.lower() not in STOP_WORDS
                )

                if 3 < len(cleaned) <= 60:
                    seen.setdefault(cleaned, None)

        return list(seen)

    def sentence_for(self, phrase: str) -> str:
        """Find the first sentence containing a given phrase."""

        low = phrase.lower()

        for sentence in self.sentences:

            if low in sentence.text.lower():
                return sentence.text

        return (
            self.sentences[0].text
            if self.sentences
            else ""
        )


# --------------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------------- #

def clean_text(text: str) -> str:
    """Clean extracted PDF text and remove common formatting artefacts."""

    if not text:
        return ""

    t = str(text)

    # Normalize Windows and old Mac line endings.
    t = t.replace("\r\n", "\n")
    t = t.replace("\r", "\n")
    t = t.replace("\f", "\n")

    # Join words broken across PDF line endings.
    # Example: machine-\nlearning -> machinelearning
    t = re.sub(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)",
        "",
        t,
    )

    # Remove standalone page numbers.
    # Example: a line containing only "12" or "Page 12".
    t = re.sub(
        r"(?im)^[ \t]*(?:page[ \t]*)?\d{1,4}[ \t]*$",
        "",
        t,
    )

    # Remove bullet symbols at the beginning of lines.
    t = re.sub(
        r"(?m)^[ \t]*[•●▪◦‣*]+[ \t]*",
        "",
        t,
    )

    # Remove table-of-contents dot leaders.
    t = re.sub(
        r"\.{3,}",
        " ",
        t,
    )

    # Normalize horizontal whitespace without destroying paragraphs.
    t = re.sub(
        r"[ \t\v]+",
        " ",
        t,
    )

    # Remove spaces before line breaks.
    t = re.sub(
        r"[ \t]+\n",
        "\n",
        t,
    )

    # Preserve paragraph boundaries, but remove excessive blank lines.
    t = re.sub(
        r"\n{3,}",
        "\n\n",
        t,
    )

    return t.strip()


# --------------------------------------------------------------------------- #
# Sentence analysis helpers
# --------------------------------------------------------------------------- #

def _fallback_entities(text: str) -> List[Tuple[str, str]]:
    """Approximate named entities using capitalization when spaCy is unavailable."""

    results: List[Tuple[str, str]] = []

    # Look for capitalized words and multi-word names.
    # Skip the first character to reduce sentence-initial false matches.
    search_text = text[1:] if len(text) > 1 else text

    pattern = (
        r"\b[A-Z][a-z]{2,}"
        r"(?:\s+[A-Z][a-z]{2,})*\b"
    )

    for match in re.finditer(pattern, search_text):

        entity = match.group(0).strip()

        if len(entity) > 2:
            results.append((entity, "MISC"))

    return results


def _build_sentence_info(
    sentence,
    parser_available: bool = False,
) -> SentenceInfo:
    """Extract linguistic information from a spaCy sentence or document span."""

    raw = sentence.text.strip()

    info = SentenceInfo(text=raw)

    info.tokens = [
        token.text
        for token in sentence
        if not token.is_space
    ]

    info.content_tokens = [
        (
            token.lemma_.lower()
            if token.lemma_
            else token.text.lower()
        )
        for token in sentence
        if (
            token.is_alpha
            and token.text.lower() not in STOP_WORDS
            and not token.is_stop
        )
    ]

    info.pos = [
        (token.text, token.pos_)
        for token in sentence
        if token.is_alpha and token.pos_
    ]

    # Named Entity Recognition.
    try:
        info.entities = [
            (entity.text, entity.label_)
            for entity in sentence.ents
        ]
    except Exception:
        info.entities = []

    # Noun chunks and dependency information require a parser.
    if parser_available:

        try:
            info.noun_chunks = [
                chunk.text
                for chunk in sentence.noun_chunks
            ]
        except Exception:
            info.noun_chunks = []

        for token in sentence:

            if (
                token.dep_ in ("nsubj", "nsubjpass")
                and not info.subject
            ):
                info.subject = token.text

            elif (
                token.dep_ in ("dobj", "pobj", "attr")
                and not info.obj
            ):
                info.obj = token.text

            if (
                token.dep_ == "ROOT"
                and token.pos_ in ("VERB", "AUX")
            ):
                info.root_verb = (
                    token.lemma_
                    if token.lemma_
                    else token.text
                )

    return info


def _fallback_sentence_info(raw: str) -> SentenceInfo:
    """Create lightweight sentence information without spaCy."""

    info = SentenceInfo(text=raw)

    info.tokens = re.findall(
        r"[A-Za-z][A-Za-z'-]*",
        raw,
    )

    info.content_tokens = [
        word.lower()
        for word in info.tokens
        if (
            word.lower() not in STOP_WORDS
            and len(word) > 2
        )
    ]

    info.entities = _fallback_entities(raw)

    return info


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def analyse(text: str) -> DocumentAnalysis:
    """Clean and analyse source text.

    Uses spaCy when available. Falls back to lightweight regex-based
    extraction if the spaCy model or required pipeline components are missing.
    """

    cleaned = clean_text(text)

    infos: List[SentenceInfo] = []

    if not cleaned:
        return DocumentAnalysis(
            clean_text="",
            sentences=[],
        )

    # Limit NLP processing to avoid excessive memory usage on huge documents.
    processing_text = cleaned[:200_000]

    try:
        nlp = get_spacy()

        doc = nlp(processing_text)

        has_parser = nlp.has_pipe("parser")

        has_sentence_segmenter = (
            has_parser
            or nlp.has_pipe("senter")
        )

        if has_sentence_segmenter:

            sentence_spans = list(doc.sents)

            for sentence in sentence_spans:

                raw = sentence.text.strip()

                if len(raw) < 30:
                    continue

                info = _build_sentence_info(
                    sentence,
                    parser_available=has_parser,
                )

                infos.append(info)

        else:
            # Without sentence boundaries, use the project's sentence splitter.
            # Run spaCy on each resulting sentence for POS and NER information.
            raw_sentences = split_sentences(processing_text)

            for raw in raw_sentences:

                raw = raw.strip()

                if len(raw) < 30:
                    continue

                sentence_doc = nlp(raw)

                info = _build_sentence_info(
                    sentence_doc,
                    parser_available=False,
                )

                infos.append(info)

    except Exception:
        # If spaCy fails, use regex-based sentence processing.
        infos = []

    # Complete fallback when spaCy is unavailable or fails.
    if not infos:

        for raw in split_sentences(processing_text):

            raw = raw.strip()

            if len(raw) < 30:
                continue

            infos.append(
                _fallback_sentence_info(raw)
            )

    # Calculate importance scores.
    _score(infos)

    # If the document is too short for normal sentence extraction,
    # preserve its content rather than returning an empty analysis.
    if not infos:

        infos = [
            SentenceInfo(
                text=processing_text[:300]
            )
        ]

    return DocumentAnalysis(
        clean_text=cleaned,
        sentences=infos,
    )


# --------------------------------------------------------------------------- #
# Important-sentence scoring
# --------------------------------------------------------------------------- #

def _score(infos: List[SentenceInfo]) -> None:
    """Score sentences using word frequency, entities and definitional cues.

    Importance =
        content-word density
        + named entity / noun signal
        + definitional sentence bonus
        + sentence-length suitability
    """

    if not infos:
        return

    # Count how frequently each meaningful word appears.
    freq: Dict[str, int] = {}

    for sentence in infos:

        for word in sentence.content_tokens:

            freq[word] = freq.get(word, 0) + 1

    peak = max(
        freq.values()
    ) if freq else 1

    # Calculate an importance score for every sentence.
    for sentence in infos:

        if not sentence.content_tokens:
            sentence.score = 0.0
            continue

        # Content-word frequency density.
        density = (
            sum(
                freq.get(word, 0)
                for word in sentence.content_tokens
            )
            / (
                len(sentence.content_tokens) * peak
            )
        )

        # Noun and named-entity signals.
        nouns = sum(
            1
            for _, pos_tag in sentence.pos
            if pos_tag in ("NOUN", "PROPN")
        )

        entity_bonus = (
            0.20
            * min(1.0, len(sentence.entities) / 3)
        )

        noun_bonus = (
            0.15
            * min(1.0, nouns / 8)
        )

        bonus = entity_bonus + noun_bonus

        # Definitions are useful question-generation targets.
        if re.search(
            r"\b(is|are|refers to|means|defined as|"
            r"consists of|known as)\b",
            sentence.text,
            re.I,
        ):
            bonus += 0.25

        # Prefer sentences with enough context but avoid very long sentences.
        length = len(sentence.text)

        fit = (
            1.0
            if 60 <= length <= 260
            else 0.6
        )

        sentence.score = (
            density + bonus
        ) * fit
