from pathlib import Path
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
from sklearn.metrics import DistanceMetric
from .functions import return_search_result_indexes
import polars as pl

DATA_PATH = Path("data")
MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_PATH = DATA_PATH / MODEL_NAME
PARQUET_NAME = "video-index.parquet"
PARQUET_PATH = DATA_PATH / PARQUET_NAME
DISTANCE_NAME = "manhattan"
DISTANCE_METRIC = DistanceMetric.get_metric(DISTANCE_NAME)

model = SentenceTransformer(MODEL_PATH.as_posix())
df = pl.scan_parquet(PARQUET_PATH.as_posix())

# FastAPI app
app = FastAPI()


# Endpoints
@app.get("/")
def health_check():
    return {"status": "OK"}


@app.get("/info")
def info():
    return {
        "name": "yt-search",
        "description": "Search API for Shaw Talebi's Yotube videos.",
    }


@app.get("/search")
def search(query: str):
    idx_result = return_search_result_indexes(query, df, model, DISTANCE_METRIC)
    return (
        df.select(["title", "video_id"]).collect()[idx_result].to_dict(as_series=False)
    )
