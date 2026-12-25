
"""The NLP core of the platform.

Pipeline
--------
    raw text
      -> spaCy / NLTK sentence + noun-chunk segmentation
      -> KeyBERT concept extraction (Sentence-Transformers backbone)
      -> Sentence-Transformers semantic understanding
           * best supporting sentence per concept
           * topic clustering (syllabus units)
           * MCQ distractor selection by embedding similarity
      -> T5 / BART question generation (Bloom-conditioned prompts)
      -> Bloom classification + difficulty + topic + CO tagging
      -> optional NLLB translation (multilingual output)

All models are lazily loaded once per process and cached.
"""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from .bloom import BLOOM_PROMPTS, BloomClassifier, verb_for


logger = logging.getLogger(__name__)

CONTEXT_MIN_SIMILARITY = float(
    os.getenv("CONTEXT_MIN_SIMILARITY", "0.30")
)

EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
QG_MODEL = os.getenv(
    "QG_MODEL",
    "valhalla/t5-base-qg-hl",
)
PARAPHRASE_MODEL = os.getenv("PARAPHRASE_MODEL", "facebook/bart-large-cnn")
TRANSLATE_MODEL = os.getenv(
    "TRANSLATE_MODEL",
    "facebook/nllb-200-distilled-600M",
)

NLLB_CODES = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
}


# --------------------------------------------------------------------------- #
# Lazy model loaders
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_keybert():
    from keybert import KeyBERT

    return KeyBERT(model=get_embedder())


@lru_cache(maxsize=1)
def get_bloom_classifier() -> BloomClassifier:
    return BloomClassifier(get_embedder())


@lru_cache(maxsize=1)
def get_qg():
    """Load the T5 question-generation model."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QG_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(QG_MODEL)
    model.eval()

    return tok, model


@lru_cache(maxsize=1)
def get_bart():
    """Load BART for condensing long passages."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(PARAPHRASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASE_MODEL)
    model.eval()

    return tok, model


@lru_cache(maxsize=1)
def get_translator():
    """Load the multilingual translation model."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TRANSLATE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_MODEL)
    model.eval()

    return tok, model


@lru_cache(maxsize=1)
def get_spacy():
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Use a blank English pipeline if the model is unavailable.
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        return nlp


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #

def split_sentences(text: str) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()

    if not clean:
        return []

    try:
        doc = get_spacy()(clean[:200_000])
        sentences = [s.text.strip() for s in doc.sents]

    except Exception:
        import nltk

        try:
            sentences = nltk.sent_tokenize(clean)
        except LookupError:
            nltk.download("punkt", quiet=True)
            sentences = nltk.sent_tokenize(clean)

    return [
        sentence
        for sentence in sentences
        if len(sentence) > 30
    ]


# --------------------------------------------------------------------------- #
# KeyBERT concept extraction
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# KeyBERT concept extraction
# --------------------------------------------------------------------------- #

def _normalise_concept(phrase: str) -> str:
    """Normalise a candidate concept for comparison."""
    phrase = phrase.lower().strip()
    phrase = re.sub(r"[^a-z0-9\s-]", " ", phrase)
    return re.sub(r"\s+", " ", phrase).strip()


def _is_valid_concept(phrase: str, source_text: str, nlp=None) -> bool:
    """Reject incomplete, non-contiguous and grammatically noisy phrases."""

    phrase = _normalise_concept(phrase)

    if not phrase:
        return False

    words = phrase.split()

    # Keep concepts reasonably short.
    if len(words) > 3:
        return False

    # Reject phrases beginning or ending with common connecting words.
    blocked_edges = {
        "a", "an", "the", "and", "or", "but", "of",
        "in", "on", "at", "to", "for", "with", "by",
        "from", "is", "are", "was", "were", "be",
        "been", "being", "as",
    }

    if words[0] in blocked_edges or words[-1] in blocked_edges:
        return False

    # A concept must occur as a continuous phrase in the source.
    pattern = (
        r"(?<![a-z0-9])"
        + r"\s+".join(re.escape(word) for word in words)
        + r"(?![a-z0-9])"
    )

    match = re.search(pattern, source_text, flags=re.IGNORECASE)

    if not match:
        return False

    # Use spaCy POS information when available.
    if nlp is not None and nlp.has_pipe("tagger"):
        try:
            doc = nlp(match.group())

            if not doc or any(token.is_punct for token in doc):
                return False

            # A standalone concept should not end in a verb or connector.
            last = doc[-1]

            if last.pos_ in {"VERB", "AUX", "ADP", "DET", "CCONJ", "SCONJ"}:
                return False

            # Reject phrases made entirely of generic function words.
            if all(token.is_stop for token in doc):
                return False

        except Exception:
            pass

    return True


def extract_concepts(text: str, top_n: int = 30) -> List[str]:
    """Extract meaningful, source-grounded concepts using KeyBERT."""

    if not text or not text.strip():
        return []

    source_text = re.sub(r"\s+", " ", text).strip()

    try:
        nlp = get_spacy()
    except Exception:
        nlp = None

    candidates = []

    try:
        # Request extra candidates because filtering will remove noisy ones.
        pairs = get_keybert().extract_keywords(
            source_text,
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            use_mmr=True,
            diversity=0.35,
            top_n=max(top_n * 3, 30),
        )

        candidates = [
            (phrase, float(score))
            for phrase, score in pairs
            if phrase and score > 0.05
        ]

    except Exception:
        logger.exception("KeyBERT concept extraction failed")

    # Add spaCy noun chunks as additional candidates.
    if nlp is not None and nlp.has_pipe("parser"):
        try:
            doc = nlp(source_text[:200_000])

            for chunk in doc.noun_chunks:
                phrase = chunk.text.strip()

                if phrase:
                    candidates.append((phrase, 0.5))

        except Exception:
            logger.exception("spaCy noun-chunk extraction failed")

    # Frequency-based fallback if both extraction methods fail.
    if not candidates:
        words = re.findall(
            r"[A-Za-z][A-Za-z-]{4,}",
            source_text.lower(),
        )

        frequency: Dict[str, int] = {}

        for word in words:
            frequency[word] = frequency.get(word, 0) + 1

        candidates = [
            (word, float(count))
            for word, count in frequency.items()
        ]

    # Validate and deduplicate concepts.
        # Validate, clean, and deduplicate concepts.
        # Validate, clean, and deduplicate concepts.
    best_scores: Dict[str, float] = {}

    action_verbs = {
        "is", "are", "was", "were", "be", "been",
        "has", "have", "had",
        "use", "uses", "used",
        "identify", "identifies", "identified",
        "include", "includes", "included",
        "provide", "provides", "provided",
        "show", "shows", "shown",
        "form", "forms", "formed",
        "make", "makes", "made",
        "contain", "contains", "contained",
        "define", "defines", "defined",
        "describe", "describes", "described",
        "explain", "explains", "explained",
    }

    for phrase, score in candidates:
        clean = _normalise_concept(phrase)

        if not clean:
            continue

        if any(word in action_verbs for word in clean.split()):
            continue

        if not _is_valid_concept(clean, source_text, nlp):
            continue

        if clean not in best_scores or score > best_scores[clean]:
            best_scores[clean] = score

    ranked = sorted(
        best_scores.items(),
        key=lambda item: (
            item[1],
            len(item[0].split()),
            len(item[0]),
        ),
        reverse=True,
    )

    multiword_concepts = [
        phrase for phrase, _ in ranked
        if len(phrase.split()) > 1
    ]

    filtered = []

    for phrase, _ in ranked:
        if len(phrase.split()) == 1 and any(
            phrase in concept.split()
            for concept in multiword_concepts
        ):
            continue

        filtered.append(phrase)

    # Rank concepts by score and phrase length.
    ranked = sorted(
        best_scores.items(),
        key=lambda item: (
            item[1],
            len(item[0].split()),
            len(item[0]),
        ),
        reverse=True,
    )

    # Remove single words already included in longer concepts.
    multiword_concepts = [
        phrase for phrase, _ in ranked
        if len(phrase.split()) > 1
    ]

    filtered = []

    for phrase, _ in ranked:
        words = phrase.split()

        if len(words) == 1 and any(
            phrase in concept.split()
            for concept in multiword_concepts
        ):
            continue

        filtered.append(phrase)

    return filtered[:top_n]



# --------------------------------------------------------------------------- #
# Sentence-Transformers semantic understanding
# --------------------------------------------------------------------------- #

class SemanticIndex:
    """Embeds sentences and concepts once, then provides semantic retrieval,
    topic clustering and distractor selection."""

    def __init__(
        self,
        sentences: List[str],
        concepts: List[str],
        topic_hint: Optional[str] = None,
        distractor_concepts: Optional[List[str]] = None,
    ):
        self.embedder = get_embedder()

        self.sentences = sentences or [
            "No usable source sentences were provided."
        ]

        self.concepts = concepts or ["concept"]
        self.topic_hint = topic_hint

        self.distractor_concepts = list(dict.fromkeys(
            item.strip()
            for item in (distractor_concepts or self.concepts)
            if isinstance(item, str) and item.strip()
        )) or self.concepts

        self.distractor_emb = self.embedder.encode(
            self.distractor_concepts,
            normalize_embeddings=True,
        )

        self.sent_emb = self.embedder.encode(
            self.sentences,
            normalize_embeddings=True,
        )

        self.concept_emb = self.embedder.encode(
            self.concepts,
            normalize_embeddings=True,
        )

        # This method must remain inside the SemanticIndex class.
        self.topics = self._cluster_topics()

    # --- Context retrieval ------------------------------------------------ #

    
    def context_for(self, concept: str) -> Optional[str]:
        """
        Retrieve up to three relevant sentences for a concept.

        Sentences are selected using semantic similarity and returned
        in their original source order.
        """

        if not concept or not concept.strip():
            return None

        if not self.sentences:
            return None

        # Convert the concept into an embedding.
        vec = self.embedder.encode(
            [concept],
            normalize_embeddings=True,
        )

        # Compare the concept with every source sentence.
        sims = np.asarray(
            vec @ self.sent_emb.T
        ).ravel()

        # Rank sentences by similarity, highest first.
        ranked_indices = np.argsort(-sims)

        selected_indices = []

        for idx in ranked_indices:
            score = float(sims[idx])

            # Stop when the remaining sentences are below threshold.
            if score < CONTEXT_MIN_SIMILARITY:
                break

            selected_indices.append(int(idx))

            # Retrieve at most three relevant sentences.
            if len(selected_indices) == 3:
                break

        if not selected_indices:
            logger.warning(
                "Context rejected | concept=%s | no relevant sentences",
                concept,
            )
            return None

        # Restore the original order in which sentences appeared.
        selected_indices.sort()

        selected_context = [
            self.sentences[idx].strip()
            for idx in selected_indices
        ]

        context = " ".join(selected_context)

        logger.info(
            "Context accepted | concept=%s | sentences=%d",
            concept,
            len(selected_context),
        )

        return context


    # --- MCQ distractors -------------------------------------------------- #

    def distractors(
        self,
        concept: str,
        k: int = 3,
    ) -> List[str]:
        """Find semantically close but non-identical concepts."""

        vec = self.embedder.encode(
            [concept],
            normalize_embeddings=True,
        )

        sims = np.asarray(
            vec @ self.distractor_emb.T
        ).ravel()

        order = np.argsort(-sims)

        out: List[str] = []

        for i in order:
            candidate = self.distractor_concepts[int(i)]

            if candidate.lower() == concept.lower():
                continue

            if candidate.lower() in concept.lower():
                continue

            out.append(candidate)

            if len(out) == k:
                break

        while len(out) < k:
            out.append("None of the above")

        return out

    # --- Topic clustering / syllabus units ------------------------------- #

    def _cluster_topics(self) -> List[Tuple[str, np.ndarray]]:
        """Group extracted concepts into topic clusters."""

        n = min(
            4,
            max(1, len(self.concepts) // 3 or 1),
        )

        try:
            from sklearn.cluster import KMeans

            km = KMeans(
                n_clusters=n,
                n_init=10,
                random_state=42,
            ).fit(self.concept_emb)

            labels = km.labels_
            centers = km.cluster_centers_

        except Exception:
            labels = np.zeros(
                len(self.concepts),
                dtype=int,
            )

            centers = self.concept_emb.mean(
                axis=0,
                keepdims=True,
            )

        topics: List[Tuple[str, np.ndarray]] = []

        for c in range(centers.shape[0]):
            members = [
                self.concepts[i]
                for i in range(len(self.concepts))
                if labels[i] == c
            ]

            name = (
                members[0].title()
                if members
                else (self.topic_hint or "General")
            )

            norm = np.linalg.norm(centers[c])
            centre = centers[c] / (norm or 1.0)

            topics.append((name, centre))

        return topics

    # --- Topic classification -------------------------------------------- #

    def topic_for(self, text: str) -> Tuple[str, int]:
        """Return the closest topic name and its unit index."""

        vec = self.embedder.encode(
            [text],
            normalize_embeddings=True,
        )[0]

        sims = [
            float(vec @ centre)
            for _, centre in self.topics
        ]

        idx = int(np.argmax(sims))

        return self.topics[idx][0], idx




def assess_bloom_suitability(
    concept: str,
    context: str,
) -> Dict[str, Dict[str, object]]:
    """
    Estimate which Bloom levels are supported by the
    available source context.

    This is an initial heuristic assessment, not a final
    guarantee of question quality.
    """

    concept = (concept or "").strip()
    context = re.sub(r"\s+", " ", context or "").strip()

    if not concept or not context:
        return {
            level: {
                "supported": False,
                "reason": "Insufficient source context.",
            }
            for level in (
                "remember",
                "understand",
                "apply",
                "analyze",
                "evaluate",
                "create",
            )
        }

    sentences = split_sentences(context)
    word_count = len(context.split())

    # Identify simple evidence of relationships and processes.
    relationship_patterns = (
        r"\b(because|therefore|results in|leads to|causes)\b",
        r"\b(relationship between|depends on|consists of)\b",
        r"\b(first|next|then|finally|followed by)\b",
        r"\b(compared with|whereas|however|unlike)\b",
    )

    relationship_evidence = any(
        re.search(pattern, context, re.IGNORECASE)
        for pattern in relationship_patterns
    )

    comparison_evidence = any(
        re.search(pattern, context, re.IGNORECASE)
        for pattern in (
            r"\b(however|whereas|unlike|in contrast)\b",
            r"\b(advantages|disadvantages|limitations|drawbacks)\b",
            r"\b(strengths|weaknesses|benefits)\b",
        )
    )

    # Check whether the source contains design or construction concepts.
    creation_evidence = bool(
        re.search(
            r"\b(design|develop|construct|build|propose|"
            r"formulate|architecture|framework|implementation|"
            r"combine|integrate)\b",
            context,
            re.IGNORECASE,
        )
    )

    # Decide which Bloom levels the source can support.
    levels = {
        "remember": {
            "supported": True,
            "reason": (
                "The source contains information that can be recalled."
            ),
        },

        "understand": {
            "supported": word_count >= 8,
            "reason": (
                "The source contains enough context to explain an idea."
                if word_count >= 8
                else "More explanatory context is needed."
            ),
        },

        "apply": {
            "supported": word_count >= 35,
            "reason": (
                "The source contains enough material for a possible "
                "application task."
                if word_count >= 35
                else "More conceptual detail is needed for a meaningful "
                     "application task."
            ),
        },

        "analyze": {
            "supported": (
                len(sentences) >= 3 and relationship_evidence
            ),
            "reason": (
                "The source contains multiple ideas and relationship evidence."
                if len(sentences) >= 3 and relationship_evidence
                else "More information about components, processes, "
                     "or relationships is needed."
            ),
        },

        "evaluate": {
            "supported": comparison_evidence,
            "reason": (
                "The source contains comparison or evaluation criteria."
                if comparison_evidence
                else "Explicit comparison criteria, strengths, limitations, "
                     "or evidence are needed."
            ),
        },

        "create": {
            "supported": (
                word_count >= 80
                and len(sentences) >= 4
                and relationship_evidence
                and creation_evidence
            ),
            "reason": (
                "The source contains several connected ideas that may "
                "support a design or proposal task."
                if (
                    word_count >= 80
                    and len(sentences) >= 4
                    and relationship_evidence
                    and creation_evidence
                )
                else "More connected concepts and detailed source "
                     "information are needed for a meaningful creation task."
            ),
        },
    }

    return levels



# --------------------------------------------------------------------------- #
# T5 / BART question generation
# --------------------------------------------------------------------------- #

def _generate(
    tok,
    model,
    prompt: str,
    max_new_tokens: int = 64,
) -> str:
    import torch

    inputs = tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

    return tok.decode(
        output[0],
        skip_special_tokens=True,
    ).strip()


def t5_question(context: str, answer: str) -> str:
    """Generate a question using T5 highlighted-answer question generation."""

    context = re.sub(r"\s+", " ", context or "").strip()
    answer = (answer or "").strip()

    if not context or not answer:
        return ""

    # Find the answer inside the source context.
    match = re.search(
        re.escape(answer),
        context,
        flags=re.IGNORECASE,
    )

    # Reject the input if the answer is not actually in the context.
    if not match:
        logger.warning(
            "Question generation skipped: answer not found in context"
        )
        return ""

    # Highlight the answer span as required by the T5 model.
    highlighted = (
        context[:match.start()]
        + "<hl> "
        + context[match.start():match.end()]
        + " <hl>"
        + context[match.end():]
    )

    prompt = f"{highlighted} </s>"

    tok, model = get_qg()

    return _generate(
        tok,
        model,
        prompt,
        max_new_tokens=64,
    )


def bart_condense(context: str) -> str:
    """Condense long context before descriptive question generation."""

    if len(context) < 220:
        return context

    tok, model = get_bart()

    return _generate(
        tok,
        model,
        context,
        max_new_tokens=48,
    )






def bloom_question(
    concept: str,
    context: str,
    level: str,
    qtype: str,
    variant: int = 0,
) -> str:
    """Create a source-grounded question for one requested Bloom level.

    T5 remains the preferred source of recall/understanding variants.
    Higher-order tasks use explicit task prompts grounded in the retrieved
    passage. Unsupported levels are not silently relabelled.
    """
    concept = (concept or "").strip()
    context = re.sub(r"\s+", " ", context or "").strip()
    level = (level or "understand").strip().lower()
    qtype = (qtype or "descriptive").strip().lower()

    if not concept or not context:
        return ""

    if level not in {"remember", "understand", "apply", "analyze", "evaluate", "create"}:
        return ""

    assessment = assess_bloom_suitability(concept, context).get(level, {})
    if not assessment.get("supported", False):
        logger.info(
            "Bloom level not supported by source | concept=%s | level=%s | reason=%s",
            concept, level, assessment.get("reason", "unknown"),
        )
        return ""

    if qtype == "fill":
        return fill_in_the_blank(context, concept)

    if level in {"remember", "understand"}:
        try:
            question = t5_question(context, concept)
            if question and _is_teacher_natural_question(question):
                return question.strip()
        except Exception:
            logger.exception("T5 question generation failed | concept=%s", concept)

    question = human_style_fallback(concept, context, level, qtype, variant=variant)
    return question.strip() if _is_teacher_natural_question(question) else ""


def _is_teacher_natural_question(question: str) -> bool:
    """Reject generic or awkwardly formatted generated questions."""

    if not question or not question.strip():
        return False

    text = question.strip().casefold()

    awkward_leads = (
        "apply the concept",
        "analyze the concept",
        "analyse the concept",
        "evaluate the concept",
        "understand the concept",
        "remember the concept",
        "create the concept",
        "with reference to:",
        "according to context:",
    )

    return not any(
        text.startswith(prefix) or prefix in text
        for prefix in awkward_leads
    )


def human_style_fallback(
    concept: str,
    context: str,
    level: str,
    qtype: str,
    variant: int = 0,
) -> str:
    """Build a concise task prompt grounded in the source passage.

    Avoids dumping the entire retrieved passage into the question. The
    supporting passage is retained separately as source evidence.
    """
    concept = (concept or "").strip().rstrip(" .?!")
    context = re.sub(r"\s+", " ", context or "").strip()
    level = (level or "understand").strip().lower()
    qtype = (qtype or "descriptive").strip().lower()

    if not concept or not context:
        return ""

    if qtype == "mcq":
        match = re.search(re.escape(concept), context, re.IGNORECASE)
        if match:
            statement = (context[:match.start()] + "_____" + context[match.end():]).strip()
            return f'Complete the source-based statement: “{statement.rstrip(" .?!")}.”'
        return f"Which option correctly identifies {concept} as described in the source material?"

    if qtype == "fill":
        return fill_in_the_blank(context, concept)

    prompt_variants = {
        "remember": [
            f"Identify the key role or defining feature of {concept} stated in the source material.",
            f"State the main purpose of {concept} according to the provided material.",
            f"Which essential function of {concept} is described in the source? Identify it clearly.",
        ],
        "understand": [
            f"Explain how {concept} works and why it is important in the context described in the source material.",
            f"Describe the purpose of {concept} and explain how it contributes to the process discussed in the source.",
            f"Interpret the role of {concept} in the provided material, using the described process to support your explanation.",
        ],
        "apply": [
            f"A team is choosing a reference model. In this new situation, consider the practical situation described by the source. Explain how {concept} would be used. Identify the relevant steps and state the expected result using the source detail: {context}",
            f"Suppose a system must perform the task associated with {concept}. Apply the method described in the source and explain how you would use it to address the task.",
            f"Given a practical problem involving {concept}, demonstrate how the principles in the source could be used to reach a solution. Explain the steps you would take.",
        ],
        "analyze": [
            f"Analyze the role of {concept} in relation to the other components or processes described in the source. Distinguish their functions and explain how the relationships affect the overall process.",
            f"Examine how {concept} interacts with the other ideas discussed in the source. Break down the roles of the key parts and explain their connections.",
            f"Compare the function of {concept} with the related components described in the source, and analyze how their interaction shapes the process.",
        ],
        "evaluate": [
            f"Evaluate the suitability of {concept} for the purpose described in the source. Establish relevant criteria from the material, identify limitations, and justify your judgement with evidence.",
            f"Assess the approach involving {concept} using the strengths, limitations, or criteria stated in the source. Defend your conclusion with evidence.",
            f"The source describes the use of {concept}. Critique its suitability for that purpose and justify your assessment using the information provided.",
        ],
        "create": [
            f"Design a solution or conceptual model that uses {concept} together with related ideas from the source. Describe the main components, how they interact, and justify your design choices.",
            f"Develop a proposed system using {concept} and other relevant concepts from the source. Outline its structure and explain how the parts would work together.",
            f"Construct a conceptual approach that incorporates {concept}. Specify the stages or components and explain how your design addresses the purpose described in the source.",
        ],
    }
    variants = prompt_variants.get(level, [])
    return variants[variant % len(variants)] if variants else ""


def fill_in_the_blank(
    context: str,
    concept: str,
) -> str:
    pattern = re.compile(
        re.escape(concept),
        re.IGNORECASE,
    )

    if pattern.search(context):
        return pattern.sub(
            "_____",
            context,
            count=1,
        )

    return (
        f"{context.rstrip('.')} is characterised by _____."
    )


# --------------------------------------------------------------------------- #
# Multilingual output (NLLB)
# --------------------------------------------------------------------------- #

def translate(text: str, lang: str) -> str:
    """Translate generated content into a supported language."""

    if lang == "en" or not text:
        return text

    code = NLLB_CODES.get(lang)

    if not code:
        return text

    try:
        import torch

        tok, model = get_translator()

        tok.src_lang = "eng_Latn"

        inputs = tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        bos = tok.convert_tokens_to_ids(code)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                forced_bos_token_id=bos,
                max_new_tokens=128,
            )

        return tok.decode(
            output[0],
            skip_special_tokens=True,
        ).strip()

    except Exception:
        logger.exception("Translation failed for language: %s", lang)
        return text
