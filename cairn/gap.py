"""Gap Analyzer: extract, normalize, match, score, rewrite."""
from typing import Literal
from pydantic import BaseModel
from . import core

ALIASES = {"k8s": "kubernetes", "js": "javascript", "postgres": "postgresql", "ts": "typescript"}
WEIGHTS = {"must": 3, "preferred": 2, "nice": 1}
STRENGTH = {"exact": 1.0, "semantic": 0.6, "missing": 0.0}

class Requirement(BaseModel):
    skill: str
    importance: Literal["must", "preferred", "nice"]

class Extraction(BaseModel):
    resume_skills: list[str]
    requirements: list[Requirement]

class Rewrite(BaseModel):
    original: str
    rewritten: str

class Rewrites(BaseModel):
    rewrites: list[Rewrite]

def normalize(skill: str) -> str:
    s = skill.strip().lower()
    return ALIASES.get(s, s)

def similarity(a: str, b: str) -> float:
    va, vb = core.embedder().encode([a, b], normalize_embeddings=True)
    return float(va @ vb)

def match(skill: str, have: set[str], sim=similarity) -> str:
    s = normalize(skill)
    if s in have:
        return "exact"
    return "semantic" if any(sim(s, h) >= 0.75 for h in have) else "missing"

def score(rows: list[dict]) -> float:
    total = sum(WEIGHTS[r["importance"]] for r in rows)
    got = sum(WEIGHTS[r["importance"]] * STRENGTH[r["status"]] for r in rows)
    return round(100 * got / total, 1) if total else 0.0

def analyze(resume: str, jd: str) -> dict:
    docs = f"<resume>{resume}</resume>\n<job>{jd}</job>\n"
    ex = core.ask_json(docs + "Extract the resume's skills and the job's requirements.", Extraction)
    have = {normalize(s) for s in ex.resume_skills}
    rows = [{**r.model_dump(), "status": match(r.skill, have)} for r in ex.requirements]
    gaps = [r["skill"] for r in rows if r["status"] != "exact"]
    rewrites = []
    if gaps:
        out = core.ask_json(docs + f"Gaps: {gaps}. Rewrite existing resume bullets toward the job's wording. "
                            "Copy each original verbatim. Never add experience, tools or numbers that "
                            "the resume does not state. Skip gaps with no honest bridge.", Rewrites)
        rewrites = [r.model_dump() for r in out.rewrites if r.original in resume]
    return {"score": score(rows), "requirements": rows,
            "missing": [r["skill"] for r in rows if r["status"] == "missing"], "rewrites": rewrites}
