"""
app/llm_module.py
-----------------
LLM-based answer evaluation.
Primary: OpenAI GPT-3.5/4
Fallback: Rule-based semantic analysis (no API key required)
"""

import os
import re
import json
from typing import Optional


# ─────────────────────────────────────────────
# Structured Prompt Builder
# ─────────────────────────────────────────────

EVALUATION_SYSTEM_PROMPT = """You are an expert academic evaluator. Your task is to evaluate a student's descriptive answer against a model answer for a given question.

Evaluate strictly and fairly. Return ONLY valid JSON with this exact structure:
{
  "score": <float between 0 and 10>,
  "missing_concepts": [<list of key concepts missing from student answer>],
  "strengths": [<list of things the student got right>],
  "feedback": "<detailed constructive feedback string>"
}

Scoring rubric:
- 9-10: Complete, accurate, well-explained, covers all key concepts
- 7-8: Good coverage, minor omissions or slight inaccuracies
- 5-6: Partial understanding, several missing concepts
- 3-4: Basic understanding, significant gaps
- 1-2: Minimal correct content, mostly wrong
- 0: Completely off-topic or blank
"""

def build_evaluation_prompt(question: str, model_answer: str, student_answer: str) -> str:
    """Build the user prompt for LLM evaluation."""
    return f"""Question: {question}

Model Answer (Reference): {model_answer}

Student Answer: {student_answer}

Evaluate the student's answer against the model answer. Return ONLY the JSON response."""


# ─────────────────────────────────────────────
# OpenAI Evaluator
# ─────────────────────────────────────────────

def evaluate_with_openai(
    question: str,
    model_answer: str,
    student_answer: str,
    api_key: Optional[str] = None,
    model: str = "gpt-3.5-turbo",
) -> Optional[dict]:
    """
    Evaluate answer using OpenAI API.

    Returns dict with keys: score, missing_concepts, strengths, feedback
    Returns None on failure.
    """
    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
                {"role": "user", "content": build_evaluation_prompt(
                    question, model_answer, student_answer
                )},
            ],
            temperature=0.3,
            max_tokens=600,
        )

        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        raw = re.sub(r"```json\s*|\s*```", "", raw).strip()
        result = json.loads(raw)
        return _validate_llm_result(result)

    except Exception as e:
        print(f"[LLM] OpenAI error: {e}")
        return None


# ─────────────────────────────────────────────
# Fallback: Anthropic Claude via API (optional)
# ─────────────────────────────────────────────

def evaluate_with_anthropic(
    question: str,
    model_answer: str,
    student_answer: str,
    api_key: Optional[str] = None,
) -> Optional[dict]:
    """Fallback using Anthropic Claude API."""
    key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        return None

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)

        prompt = build_evaluation_prompt(question, model_answer, student_answer)
        message = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=600,
            system=EVALUATION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip()
        raw = re.sub(r"```json\s*|\s*```", "", raw).strip()
        result = json.loads(raw)
        return _validate_llm_result(result)
    except Exception as e:
        print(f"[LLM] Anthropic error: {e}")
        return None


# ─────────────────────────────────────────────
# Fallback: Rule-Based Evaluator
# ─────────────────────────────────────────────

def evaluate_with_rules(
    question: str,
    model_answer: str,
    student_answer: str,
) -> dict:
    """
    Rule-based fallback evaluator using keyword overlap.
    No API key required. Less accurate but always available.
    """
    from utils.preprocessing import preprocess

    model_tokens = set(preprocess(model_answer).split())
    student_tokens = set(preprocess(student_answer).split())

    if not model_tokens:
        return _default_result("Model answer is empty.")

    overlap = model_tokens & student_tokens
    missing_tokens = model_tokens - student_tokens
    coverage = len(overlap) / len(model_tokens) if model_tokens else 0

    # Score based on coverage
    score = round(coverage * 10, 2)

    # Pick representative missing concepts (top 5 longest tokens)
    missing_concepts = sorted(list(missing_tokens), key=len, reverse=True)[:5]

    # Strengths: matched important tokens
    strengths_tokens = sorted(list(overlap), key=len, reverse=True)[:5]
    strengths = [f"Mentioned: {t}" for t in strengths_tokens] if strengths_tokens else ["Some relevant content present"]

    # Feedback
    if score >= 8:
        feedback = "Excellent answer! Covers most key concepts from the model answer."
    elif score >= 6:
        feedback = "Good answer with adequate coverage. Some concepts could be expanded."
    elif score >= 4:
        feedback = "Partial answer. Several important concepts from the model answer are missing."
    else:
        feedback = "Insufficient answer. Please review the topic and include key concepts."

    return {
        "score": score,
        "missing_concepts": missing_concepts,
        "strengths": strengths,
        "feedback": feedback,
        "method": "rule-based",
    }


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────

def evaluate_with_llm(
    question: str,
    model_answer: str,
    student_answer: str,
    api_key: Optional[str] = None,
) -> dict:
    """
    Primary evaluation entry point.
    Tries OpenAI → Anthropic → Rule-based fallback in order.

    Returns:
        dict with: score, missing_concepts, strengths, feedback, method
    """
    # Try OpenAI first
    result = evaluate_with_openai(question, model_answer, student_answer, api_key)
    if result:
        result["method"] = "openai"
        return result

    # Try Anthropic
    result = evaluate_with_anthropic(question, model_answer, student_answer)
    if result:
        result["method"] = "anthropic"
        return result

    # Fallback to rule-based
    print("[LLM] Using rule-based fallback evaluator.")
    return evaluate_with_rules(question, model_answer, student_answer)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _validate_llm_result(result: dict) -> dict:
    """Ensure all required keys exist with valid types."""
    validated = {
        "score": float(result.get("score", 5.0)),
        "missing_concepts": list(result.get("missing_concepts", [])),
        "strengths": list(result.get("strengths", [])),
        "feedback": str(result.get("feedback", "No feedback provided.")),
    }
    # Clamp score to [0, 10]
    validated["score"] = max(0.0, min(10.0, validated["score"]))
    return validated


def _default_result(reason: str = "") -> dict:
    return {
        "score": 0.0,
        "missing_concepts": [],
        "strengths": [],
        "feedback": f"Could not evaluate. {reason}",
        "method": "default",
    }


if __name__ == "__main__":
    q = "What is photosynthesis?"
    ma = "Photosynthesis converts light energy into glucose using CO2, water, and chlorophyll."
    sa = "Plants make food using sunlight."
    result = evaluate_with_llm(q, ma, sa)
    print(result)
