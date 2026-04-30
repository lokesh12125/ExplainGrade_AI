"""
app/main.py
-----------
FastAPI backend for ExplainGrade-AI.
Provides REST API endpoints for answer evaluation.
"""

import json
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.evaluator import evaluate_answer, evaluate_batch

# ─────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────

app = FastAPI(
    title="ExplainGrade-AI",
    description="LLM-Based Descriptive Answer Evaluation System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins for demo purposes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    question: str         = Field(..., min_length=5,  example="What is photosynthesis?")
    model_answer: str     = Field(..., min_length=10, example="Photosynthesis converts sunlight into glucose...")
    student_answer: str   = Field(..., min_length=2,  example="Plants make food using sunlight.")
    api_key: Optional[str] = Field(None, description="Optional OpenAI API key")


class BatchEvaluateRequest(BaseModel):
    records: list         = Field(..., description="List of {question, model_answer, student_answer} dicts")
    api_key: Optional[str] = Field(None)


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "message": "ExplainGrade-AI API is running.",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "version": "1.0.0"}


@app.post("/evaluate", tags=["Evaluation"])
def evaluate(request: EvaluateRequest):
    """
    Evaluate a single student answer against a model answer.

    Returns:
      - Final hybrid score (0–10)
      - Similarity score
      - LLM score
      - Grade
      - Missing concepts
      - Strengths
      - Detailed feedback
    """
    result = evaluate_answer(
        question=request.question,
        model_answer=request.model_answer,
        student_answer=request.student_answer,
        api_key=request.api_key,
    )

    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    return result


@app.post("/evaluate/batch", tags=["Evaluation"])
def batch_evaluate(request: BatchEvaluateRequest):
    """
    Evaluate multiple student answers in batch.
    """
    if not request.records:
        raise HTTPException(status_code=400, detail="No records provided.")

    results = evaluate_batch(request.records, api_key=request.api_key)
    return {"count": len(results), "results": results}


@app.get("/dataset", tags=["Data"])
def get_dataset():
    """Return the built-in sample dataset."""
    dataset_path = Path("data/dataset.json")
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")
    with open(dataset_path) as f:
        data = json.load(f)
    return {"count": len(data), "records": data}


@app.get("/dataset/evaluate", tags=["Data"])
def evaluate_dataset(
    max_records: int = Query(5, ge=1, le=15, description="Max records to evaluate"),
    api_key: Optional[str] = Query(None),
):
    """
    Run evaluation on the built-in dataset and return results.
    """
    dataset_path = Path("data/dataset.json")
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    with open(dataset_path) as f:
        data = json.load(f)

    records = data[:max_records]
    results = evaluate_batch(records, api_key=api_key)
    return {"count": len(results), "results": results}
