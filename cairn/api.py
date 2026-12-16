from fastapi import FastAPI
from pydantic import BaseModel, Field
from . import docs, gap, triage

app = FastAPI(title="Cairn")

class Ask(BaseModel):
    question: str = Field(min_length=1)

class Gap(BaseModel):
    resume: str
    jd: str

class Ticket(BaseModel):
    text: str = Field(min_length=1)

@app.post("/docs/ask")
def ask(body: Ask):
    return docs.answer(body.question)

@app.post("/gap/analyze")
def analyze(body: Gap):
    return gap.analyze(body.resume, body.jd)

@app.post("/triage/classify")
def classify(body: Ticket):
    return triage.classify(body.text)
