from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data_store import DataStore
from .modeling import TrainingError, train_logistic_regression

app = FastAPI(title="Churn Modeling Service", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

data_store = DataStore()


class TrainRequest(BaseModel):
    target: str
    features: List[str]
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    random_state: int = 42
    class_weight: Optional[str] = "balanced"
    max_iter: int = Field(default=300, ge=50, le=1000)


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV uploads are supported at the moment.",
        )

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read CSV: {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file has no rows."
        )

    dataset_id = data_store.add(df)
    preview_df = df.head(5)
    preview = (
        preview_df.infer_objects()
        .where(pd.notnull(preview_df), None)
        .to_dict(orient="records")
    )

    return {
        "dataset_id": dataset_id,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "preview": preview,
    }


@app.get("/api/datasets/{dataset_id}/columns")
async def describe_columns(dataset_id: str):
    df = data_store.get(dataset_id)
    column_info = []
    for col in df.columns:
        column_info.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "unique": int(df[col].nunique(dropna=True)),
                "missing": int(df[col].isna().sum()),
            }
        )
    return {"row_count": int(len(df)), "columns": column_info}


@app.post("/api/datasets/{dataset_id}/train")
async def train(dataset_id: str, request: TrainRequest):
    df = data_store.get(dataset_id)

    try:
        result = train_logistic_regression(
            df=df,
            target=request.target,
            features=request.features,
            test_size=request.test_size,
            random_state=request.random_state,
            class_weight=request.class_weight or None,
            max_iter=request.max_iter,
        )
    except TrainingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return result


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
