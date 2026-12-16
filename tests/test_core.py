from cairn import docs, gap, triage

def test_chunks_keep_heading_path():
    c = docs.chunk_text("# Guide\n## Auth\nUse tokens.", "a.md")
    assert c[0]["heading"] == "Guide > Auth"

def test_rrf_rewards_agreement():
    assert docs.rrf([[1, 2], [2, 3]])[0] == 2

def test_unanswerable_has_zero_confidence():
    assert docs.confidence([0.99], False) == 0

def test_gap_alias_and_score():
    status = gap.match("k8s", {"kubernetes"}, sim=lambda a, b: 0)
    assert status == "exact"
    rows = [{"importance": "must", "status": status}, {"importance": "nice", "status": "missing"}]
    assert gap.score(rows) == 75.0

def test_escalation_rule_wins():
    out = triage.apply_rules("We will take legal action", {"urgency": "low", "route_to": "sales", "confidence": 0.5})
    assert out["urgency"] == "critical" and out["route_to"] == "abuse/legal" and out["needs_review"]
