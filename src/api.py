"""
Phase 7 - FastAPI scoring service.

Run from the project root:  uvicorn src.api:app --reload
Docs (try every endpoint in the browser):  http://127.0.0.1:8000/docs
"""
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import service

app = FastAPI(title="Credit Risk Scoring API", version="1.0")


class Application(BaseModel):
    annual_income: float = Field(..., gt=0, le=5_000_000, examples=[48000])
    emp_length: Optional[float] = Field(None, ge=0, le=10, description="years, 10 = 10+; null if not reported")
    home_ownership: Literal["RENT", "OWN", "MORTGAGE"] = "RENT"
    verification_status: Literal["Verified", "Source Verified", "Not Verified"] = "Verified"
    fico: int = Field(..., ge=300, le=850, examples=[655])
    credit_history_months: int = Field(..., ge=0, le=900, examples=[40])
    open_accounts: int = Field(..., ge=0, le=100, examples=[7])
    total_accounts: int = Field(..., ge=1, le=200, examples=[15])
    delinq_2yrs: int = Field(0, ge=0, le=50)
    inquiries_6m: int = Field(0, ge=0, le=50)
    public_records: int = Field(0, ge=0, le=50)
    revol_util: Optional[float] = Field(None, ge=0, le=200, examples=[78])
    dti: float = Field(..., ge=0, le=100, examples=[31.5])
    purpose: Literal["debt_consolidation", "credit_card", "home_improvement", "major_purchase",
                     "small_business", "medical", "car", "other"] = "debt_consolidation"
    loan_amount: float = Field(..., ge=500, le=100_000, examples=[15000])
    term: Literal[36, 60] = 36
    installment: float = Field(..., gt=0, examples=[480.0])
    channel: str = Field("online", examples=["online"])


class WhatIf(BaseModel):
    application: Application
    changes: dict = Field(..., examples=[{"dti": 15, "revol_util": 30}])


@app.get("/health")
def health():
    return {"status": "ok", "model_version": service.MODEL_VERSION}


@app.post("/score")
def score(a: Application):
    return service.score_applicant(a.model_dump())


@app.post("/what-if")
def what_if(w: WhatIf):
    bad = set(w.changes) - set(Application.model_fields)
    if bad:
        raise HTTPException(422, f"unknown fields: {sorted(bad)}")
    return service.what_if(w.application.model_dump(), w.changes)


@app.get("/applicants/{loan_id}")
def applicant(loan_id: int):
    r = service.get_applicant(loan_id)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/monitoring/{month}")
def monitoring(month: str):
    r = service.drift_report(month)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/model/performance")
def performance():
    return service.model_performance()
