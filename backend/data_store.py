import uuid
from typing import Dict

import pandas as pd
from fastapi import HTTPException, status


class DataStore:
    """
    In-memory dataset registry. Suitable for prototyping; swap out with a real
    store (database, blob) for production use.
    """

    def __init__(self) -> None:
        self._datasets: Dict[str, pd.DataFrame] = {}

    def add(self, df: pd.DataFrame) -> str:
        dataset_id = str(uuid.uuid4())
        self._datasets[dataset_id] = df
        return dataset_id

    def get(self, dataset_id: str) -> pd.DataFrame:
        df = self._datasets.get(dataset_id)
        if df is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset {dataset_id} not found. Upload data before training.",
            )
        return df.copy()
