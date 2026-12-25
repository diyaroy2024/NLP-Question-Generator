
"""Pydantic schemas — mirror src/lib/types.ts on the React side."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


BloomLevel = Literal[
    "remember", "understand", "apply",
    "analyze", "evaluate", "create"
]

Language = Literal["en", "hi", "ta", "te", "mr"]

QuestionType = Literal["mcq", "fill", "descriptive"]

Difficulty = Literal["easy", "medium", "hard"]

EvidenceStatus = Literal["direct", "partial", "unsupported"]


class DifficultyMix(BaseModel):
    easy: int = Field(default=30, ge=0, le=100)
    medium: int = Field(default=50, ge=0, le=100)
    hard: int = Field(default=20, ge=0, le=100)

    @model_validator(mode="after")
    def validate_mix(self):
        if self.easy + self.medium + self.hard == 0:
            raise ValueError(
                "At least one difficulty percentage must be greater than zero."
            )
        return self


class PaperConfig(BaseModel):
    language: Language = "en"

    totalMarks: int = Field(default=50, ge=1, le=1000)

    questionCount: int = Field(default=10, ge=1, le=50)

    marksPerQuestion: List[int] = Field(
        default_factory=list,
        max_length=50,
    )

    bloomLevels: List[BloomLevel] = Field(
        default_factory=lambda: [
            "remember", "understand", "apply"
        ],
        min_length=1,
    )

    types: List[QuestionType] = Field(
        default_factory=lambda: [
            "mcq", "fill", "descriptive"
        ],
        min_length=1,
    )

    difficultyMix: DifficultyMix = Field(
        default_factory=DifficultyMix
    )

    topicHint: Optional[str] = None

    @model_validator(mode="after")
    def validate_marking_scheme(self):

        if self.marksPerQuestion:

            if len(self.marksPerQuestion) != self.questionCount:
                raise ValueError(
                    "marksPerQuestion must contain one value "
                    "for every question."
                )

            if any(mark < 1 or mark > 100 for mark in self.marksPerQuestion):
                raise ValueError(
                    "Each question must have between 1 and 100 marks."
                )

            self.totalMarks = sum(self.marksPerQuestion)

        elif self.totalMarks < self.questionCount:

            raise ValueError(
                "Total marks must be at least equal to the "
                "number of questions."
            )

        return self


class SourcePage(BaseModel):
    page: int = Field(ge=1)
    text: str


class GenerateRequest(BaseModel):
    text: str = Field(min_length=1)

    config: PaperConfig = Field(
        default_factory=PaperConfig
    )

    title: str = Field(
        default="Untitled Paper",
        max_length=200,
    )

    sourceName: Optional[str] = None

    sourcePages: Optional[List[SourcePage]] = None

    @model_validator(mode="after")
    def validate_source_text(self):

        if not self.text.strip():
            raise ValueError(
                "Source text cannot be empty or contain only whitespace."
            )

        return self


class GeneratedQuestion(BaseModel):
    id: str
    type: QuestionType
    bloom: BloomLevel
    difficulty: Difficulty
    marks: int = Field(ge=1)

    question: str
    options: Optional[List[str]] = None
    answer: str

    keywords: Optional[List[str]] = None
    topic: Optional[str] = None
    co: Optional[str] = None

    sourceReference: Optional[str] = None
    sourceEvidence: Optional[str] = None
    evidenceStatus: Optional[EvidenceStatus] = None
    evidenceWarning: Optional[str] = None


class GeneratedPaper(BaseModel):
    id: str
    title: str
    createdAt: str
    config: PaperConfig
    questions: List[GeneratedQuestion]
    sourcePreview: str

    coverageReport: Optional[dict] = None
    qualityReport: Optional[dict] = None
