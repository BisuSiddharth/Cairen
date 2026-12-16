"""Docs Assistant: chunk, hybrid retrieve, gate, answer, verify."""
import json, math, os, re, sys
from pathlib import Path
from pydantic import BaseModel
from . import core

INDEX = Path(os.getenv("CAIRN_INDEX", "index.json"))

def chunk_text(text: str, source: str, page=None, size=300, overlap=45) -> list[dict]:
    """Split on headings, then by word budget (about 400 tokens)."""
    chunks, path, buf, fenced = [], [], [], False
    def flush():
        words = " ".join(buf).split()
        heading = " > ".join(h for _, h in path)
        for i in range(0, len(words), size - overlap):
            chunks.append({"source": source, "page": page, "heading": heading,
                           "text": " ".join(words[i:i + size])})
            if i + size >= len(words):
                break
        buf.clear()
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced or page else re.match(r"(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m[1])
            path[:] = [p for p in path if p[0] < level] + [(level, m[2])]
        else:
            buf.append(line)
    flush()
    return chunks

def ingest(folder: str) -> int:
    chunks = []
    for f in sorted(Path(folder).rglob("*")):
        if f.suffix.lower() == ".md":
            chunks += chunk_text(f.read_text(encoding="utf-8"), f.name)
        elif f.suffix.lower() == ".pdf":
            import pymupdf
            for n, page in enumerate(pymupdf.open(f), 1):
                chunks += chunk_text(page.get_text(), f.name, page=n)
    if chunks:
        vectors = core.embedder().encode([f"{c['heading']}\n{c['text']}" for c in chunks],
                                         normalize_embeddings=True)
        for c, v in zip(chunks, vectors):
            c["vector"] = v.tolist()
    INDEX.write_text(json.dumps(chunks))
    return len(chunks)

def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

def tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())

def retrieve(question: str) -> list[tuple[float, dict]]:
    from rank_bm25 import BM25Okapi
    chunks = json.loads(INDEX.read_text()) if INDEX.exists() else []
    if not chunks:
        return []
    q = core.embedder().encode(question, normalize_embeddings=True)
    dense = [sum(a * b for a, b in zip(q, c["vector"])) for c in chunks]
    sparse = BM25Okapi([tokens(f"{c['heading']} {c['text']}") for c in chunks]).get_scores(tokens(question))
    order = lambda s: sorted(range(len(s)), key=lambda i: s[i], reverse=True)[:20]
    top = rrf([order(dense), order(sparse)])[:20]
    logits = core.reranker().predict([(question, chunks[i]["text"]) for i in top])
    scored = [(1 / (1 + math.exp(-float(s))), chunks[i]) for s, i in zip(logits, top)]
    return sorted(scored, key=lambda x: x[0], reverse=True)[:5]

class Answerable(BaseModel):
    answerable: bool

class Sentence(BaseModel):
    text: str
    citations: list[int]

class Draft(BaseModel):
    sentences: list[Sentence]

class Verdicts(BaseModel):
    supported: list[bool]

def confidence(scores: list[float], answerable: bool) -> float:
    if not scores or not answerable:
        return 0.0
    margin = scores[0] - (scores[1] if len(scores) > 1 else 0)
    return 0.6 * scores[0] + 0.1 * margin + 0.3

def answer(question: str) -> dict:
    hits = retrieve(question)
    context = "\n".join(f"<chunk id='{n}'>{c['heading']}\n{c['text']}</chunk>"
                        for n, (_, c) in enumerate(hits, 1))
    prompt = f"{context}\n<question>{question}</question>\n"
    ok = bool(hits) and core.ask_json(prompt + "Can the question be answered only from these chunks?", Answerable).answerable
    score = confidence([s for s, _ in hits], ok)
    sources = [{"id": n, "source": c["source"], "heading": c["heading"], "page": c["page"]}
               for n, (_, c) in enumerate(hits, 1)]
    fallback = {"answer": "I couldn't find a reliable answer in the indexed documents.",
                "confidence": score, "fallback": True, "citations": sources[:2]}
    if score < float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")):
        return fallback
    draft = core.ask_json(prompt + "Answer from the chunks only. Cite chunk ids for each sentence.", Draft)
    cited = [s for s in draft.sentences if s.citations and all(1 <= i <= len(hits) for i in s.citations)]
    if not cited:
        return fallback
    claims = json.dumps([s.model_dump() for s in cited])
    verdicts = core.ask_json(f"{context}\n<claims>{claims}</claims>\nFor each claim in order, do its cited chunks support it?", Verdicts).supported
    if len(verdicts) != len(cited):
        return fallback
    kept = [s for s, good in zip(cited, verdicts) if good]
    if not kept:
        return fallback
    used = {i for s in kept for i in s.citations}
    return {"answer": " ".join(s.text + "".join(f"[{i}]" for i in s.citations) for s in kept),
            "confidence": score, "fallback": False, "citations": [x for x in sources if x["id"] in used]}

if __name__ == "__main__":
    print(ingest(sys.argv[1]), "chunks indexed")
