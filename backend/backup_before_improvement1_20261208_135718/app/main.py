
"""FastAPI entrypoint.

Auth (JWT, email + password):
    POST /auth/register
    POST /auth/login
    GET  /auth/me
    GET  /auth/status

Data (all scoped to the signed-in user):
    POST   /generate
    GET    /papers
    GET    /papers/{id}
    DELETE /papers/{id}
    GET    /documents
    GET    /questions
    GET    /analytics
    GET    /health

Run:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import uuid

from datetime import datetime, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from .auth import current_user, router as auth_router
from .db import collection, db_ready
from .generator import build_paper
from .schemas import GeneratedPaper, GenerateRequest
from .validate import validate_source


# --------------------------------------------------------------------------- #
# Logging configuration
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("uvicorn.error")


# --------------------------------------------------------------------------- #
# FastAPI application
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="NLP Question Paper Generation API",
    description=(
        "KeyBERT concept extraction + Sentence-Transformers semantic retrieval + "
        "T5/BART question generation with Bloom's Taxonomy classification, "
        "difficulty blueprinting and Course Outcome mapping. "
        "JWT authentication with per-user MongoDB storage for documents, "
        "questions, papers, users and analytics."
    ),
    version="2.0.0",
)


# --------------------------------------------------------------------------- #
# CORS configuration
# --------------------------------------------------------------------------- #

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        (
            "http://localhost:8080,"
            "http://localhost:8081,"
            "http://localhost:5173,"
            "http://localhost:3000"
        ),
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["*"],
    allow_origin_regex=r"https://.*\.lovable\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Authentication routes
# --------------------------------------------------------------------------- #

app.include_router(auth_router)


# --------------------------------------------------------------------------- #
# Utility functions
# --------------------------------------------------------------------------- #

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(
    user_id: str,
    event: str,
    meta: Dict[str, Any] | None = None,
    paper_id: str | None = None,
) -> None:
    col = collection("analytics")

    if col is None:
        return

    try:
        col.insert_one(
            {
                "id": str(uuid.uuid4()),
                "userId": user_id,
                "event": event,
                "paperId": paper_id,
                "meta": meta or {},
                "createdAt": _now(),
            }
        )

    except Exception:
        logger.exception("Analytics event could not be saved.")


# --------------------------------------------------------------------------- #
# Health check
# --------------------------------------------------------------------------- #

@app.get("/health")
def health() -> dict:
    logger.info("Health check requested.")

    return {
        "status": "ok",
        "database": db_ready(),
        "accountsEnabled": db_ready(),
        "models": {
            "keywords": "KeyBERT",
            "semantic": os.getenv(
                "EMBED_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            "generation": os.getenv(
                "QG_MODEL",
                "valhalla/t5-base-qg-hl",
            ),
        },
    }


# --------------------------------------------------------------------------- #
# Generate question paper
# --------------------------------------------------------------------------- #

@app.post("/generate", response_model=GeneratedPaper)
def generate(
    req: GenerateRequest,
    user: Dict[str, Any] = Depends(current_user),
) -> GeneratedPaper:

    print("\n========== GENERATION REQUEST RECEIVED ==========", flush=True)

    logger.info("Generate endpoint called.")

    logger.info(
        "Input details | title=%s | characters=%s | source_pages=%s",
        req.title,
        len(req.text),
        len(req.sourcePages or []),
    )

    # Validate uploaded or pasted source material.
    print("DEBUG: Validating source material...", flush=True)

    problem = validate_source(req.text)

    if problem:
        logger.warning("Source validation failed: %s", problem)
        raise HTTPException(
            status_code=422,
            detail=problem,
        )

    # Generate the question paper.
    try:
        print("DEBUG: Starting build_paper()...", flush=True)

        logger.info("Calling build_paper().")

        paper = build_paper(req)

        print("DEBUG: build_paper() completed successfully.", flush=True)

        logger.info(
            "Question generation completed | paper_id=%s | questions=%s",
            paper.id,
            len(paper.questions),
        )

    except Exception as exc:
        logger.exception("Question paper generation failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {exc}",
        ) from exc

    # Get the signed-in user's ID.
    uid = user["id"]

    # MongoDB collections.
    docs = collection("documents")
    papers_col = collection("papers")
    questions_col = collection("questions")

    # Save uploaded/pasted source material.
    if docs is not None:
        try:
            docs.insert_one(
                {
                    "id": str(uuid.uuid4()),
                    "userId": uid,
                    "name": req.title or "Pasted text",
                    "chars": len(req.text),
                    "preview": req.text[:300],
                    "text": req.text,
                    "sourcePages": [
                        page.model_dump()
                        for page in (req.sourcePages or [])
                    ],
                    "createdAt": _now(),
                }
            )

            logger.info("Source document saved successfully.")

        except Exception:
            logger.exception("MongoDB document save failed.")

    # Save generated paper and its questions.
    if papers_col is not None:
        try:
            record = paper.model_dump()
            record["userId"] = uid

            papers_col.replace_one(
                {
                    "id": paper.id,
                    "userId": uid,
                },
                record,
                upsert=True,
            )

            if questions_col is not None:
                questions_col.delete_many(
                    {
                        "paperId": paper.id,
                        "userId": uid,
                    }
                )

                rows = [
                    {
                        **question.model_dump(),
                        "userId": uid,
                        "paperId": paper.id,
                        "createdAt": paper.createdAt,
                    }
                    for question in paper.questions
                ]

                if rows:
                    questions_col.insert_many(rows)

            logger.info("Paper and questions saved successfully.")

        except Exception:
            logger.exception("MongoDB paper save failed.")

    # Record analytics.
    _log(
        uid,
        "paper_generated",
        {
            "questions": len(paper.questions),
            "totalMarks": paper.config.totalMarks,
            "language": paper.config.language,
        },
        paper.id,
    )

    print("========== GENERATION REQUEST COMPLETED ==========\n", flush=True)

    return paper


# --------------------------------------------------------------------------- #
# Get all papers belonging to the signed-in user
# --------------------------------------------------------------------------- #

@app.get("/papers", response_model=List[GeneratedPaper])
def papers(
    limit: int = 50,
    user: Dict[str, Any] = Depends(current_user),
) -> List[GeneratedPaper]:

    col = collection("papers")

    if col is None:
        return []

    docs = (
        col.find(
            {"userId": user["id"]},
            {"_id": 0, "userId": 0},
        )
        .sort("createdAt", -1)
        .limit(max(1, min(limit, 200)))
    )

    return [
        GeneratedPaper(**document)
        for document in docs
    ]


# --------------------------------------------------------------------------- #
# Get one paper
# --------------------------------------------------------------------------- #

@app.get("/papers/{paper_id}", response_model=GeneratedPaper)
def paper_by_id(
    paper_id: str,
    user: Dict[str, Any] = Depends(current_user),
) -> GeneratedPaper:

    col = collection("papers")

    doc = (
        None
        if col is None
        else col.find_one(
            {
                "id": paper_id,
                "userId": user["id"],
            },
            {"_id": 0, "userId": 0},
        )
    )

    if not doc:
        raise HTTPException(
            status_code=404,
            detail="Paper not found.",
        )

    return GeneratedPaper(**doc)


# --------------------------------------------------------------------------- #
# Delete paper and its questions
# --------------------------------------------------------------------------- #

@app.delete("/papers/{paper_id}")
def delete_paper(
    paper_id: str,
    user: Dict[str, Any] = Depends(current_user),
) -> dict:

    col = collection("papers")

    if col is None:
        raise HTTPException(
            status_code=503,
            detail="Database not configured.",
        )

    result = col.delete_one(
        {
            "id": paper_id,
            "userId": user["id"],
        }
    )

    if result.deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Paper not found.",
        )

    qcol = collection("questions")

    if qcol is not None:
        qcol.delete_many(
            {
                "paperId": paper_id,
                "userId": user["id"],
            }
        )

    _log(
        user["id"],
        "paper_deleted",
        {},
        paper_id,
    )

    return {"deleted": True}


# --------------------------------------------------------------------------- #
# Get uploaded/pasted source documents
# --------------------------------------------------------------------------- #

@app.get("/documents")
def documents(
    limit: int = 50,
    user: Dict[str, Any] = Depends(current_user),
) -> List[dict]:

    col = collection("documents")

    if col is None:
        return []

    return list(
        col.find(
            {"userId": user["id"]},
            {
                "_id": 0,
                "userId": 0,
                "text": 0,
            },
        )
        .sort("createdAt", -1)
        .limit(max(1, min(limit, 200)))
    )


# --------------------------------------------------------------------------- #
# Get question bank
# --------------------------------------------------------------------------- #

@app.get("/questions")
def questions(
    limit: int = 200,
    user: Dict[str, Any] = Depends(current_user),
) -> List[dict]:

    col = collection("questions")

    if col is None:
        return []

    return list(
        col.find(
            {"userId": user["id"]},
            {
                "_id": 0,
                "userId": 0,
            },
        )
        .sort("createdAt", -1)
        .limit(max(1, min(limit, 1000)))
    )


# --------------------------------------------------------------------------- #
# Analytics dashboard
# --------------------------------------------------------------------------- #

@app.get("/analytics")
def analytics(
    user: Dict[str, Any] = Depends(current_user),
) -> dict:

    qcol = collection("questions")
    pcol = collection("papers")

    if qcol is None or pcol is None:
        return {
            "papers": 0,
            "questions": 0,
            "bloom": {},
            "types": {},
            "difficulty": {},
            "languages": {},
        }

    uid = user["id"]

    bloom: Dict[str, int] = {}
    types: Dict[str, int] = {}
    difficulty: Dict[str, int] = {}
    languages: Dict[str, int] = {}

    total_marks = 0

    # Collect question statistics.
    for question in qcol.find(
        {"userId": uid},
        {
            "_id": 0,
            "bloom": 1,
            "type": 1,
            "difficulty": 1,
            "marks": 1,
        },
    ):

        bloom_level = question.get("bloom", "?")
        question_type = question.get("type", "?")
        question_difficulty = question.get("difficulty", "?")

        bloom[bloom_level] = bloom.get(bloom_level, 0) + 1

        types[question_type] = (
            types.get(question_type, 0) + 1
        )

        difficulty[question_difficulty] = (
            difficulty.get(question_difficulty, 0) + 1
        )

        total_marks += int(
            question.get("marks", 0) or 0
        )

    # Collect paper and language statistics.
    paper_count = 0

    for paper_record in pcol.find(
        {"userId": uid},
        {
            "_id": 0,
            "config": 1,
        },
    ):

        paper_count += 1

        language = (
            paper_record.get("config") or {}
        ).get("language", "en")

        languages[language] = (
            languages.get(language, 0) + 1
        )

    return {
        "papers": paper_count,
        "questions": sum(types.values()),
        "totalMarks": total_marks,
        "bloom": bloom,
        "types": types,
        "difficulty": difficulty,
        "languages": languages,
    }
