"""Run from the project root:  python -m pytest -q"""
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

RISKY = {"annual_income": 32000, "emp_length": 1, "home_ownership": "RENT",
         "verification_status": "Not Verified", "fico": 615, "credit_history_months": 20,
         "open_accounts": 6, "total_accounts": 10, "delinq_2yrs": 2, "inquiries_6m": 4,
         "public_records": 0, "revol_util": 92, "dti": 34, "purpose": "small_business",
         "loan_amount": 18000, "term": 60, "installment": 520, "channel": "online"}
SAFE = {**RISKY, "annual_income": 120000, "emp_length": 10, "home_ownership": "MORTGAGE",
        "verification_status": "Verified", "fico": 790, "credit_history_months": 240,
        "delinq_2yrs": 0, "inquiries_6m": 0, "revol_util": 12, "dti": 9,
        "purpose": "credit_card", "loan_amount": 8000, "term": 36, "installment": 260}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_risky_declined_with_reasons():
    r = client.post("/score", json=RISKY).json()
    assert r["decision"] == "decline" and 1 <= len(r["reason_codes"]) <= 4


def test_safe_approved():
    r = client.post("/score", json=SAFE).json()
    assert r["decision"] == "approve" and r["reason_codes"] == []


def test_monotonic_fico():
    lo = client.post("/score", json={**SAFE, "fico": 650}).json()["pd"]
    hi = client.post("/score", json={**SAFE, "fico": 750}).json()["pd"]
    assert hi < lo


def test_unseen_channel_warns():
    r = client.post("/score", json={**SAFE, "channel": "broker"}).json()
    assert any("never seen" in w for w in r["warnings"])


def test_validation_rejects_bad_fico():
    assert client.post("/score", json={**SAFE, "fico": 950}).status_code == 422


def test_api_matches_batch_scores():
    """Training/serving skew check: API must reproduce the stored batch PD exactly."""
    from src import service
    t = service._test_scored()
    for loan_id in t.index[:25]:
        a = service.get_applicant(int(loan_id))
        r = client.post("/score", json=a["application"]).json()
        assert abs(r["pd"] - a["pd"]) < 1e-4, loan_id


def test_monitoring_month():
    r = client.get("/monitoring/2024-05").json()
    assert any(f["feature"] == "revol_util" for f in r["feature_alerts"])
