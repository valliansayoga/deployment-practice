import numpy as np
from sentence_transformers import SentenceTransformer
from polars.lazyframe.frame import LazyFrame
from sklearn.metrics import DistanceMetric


def return_search_result_indexes(
    query: str,
    df: LazyFrame,
    model: SentenceTransformer,
    dist: DistanceMetric,
):
    """
    Function to return indexes of top search results

    Parameters
    ----------
    query
        Query string
    df
        Polars lazy frame
    model
        Sentence transformer model
    dist
        The distance metric
    """
    query_embedding = model.encode(query).reshape(1, -1)
    column_names = df.collect_schema().names()
    dist_arr = dist.pairwise(
        df.select(column_names[4:388]).collect(), query_embedding
    ) + dist.pairwise(df.select(column_names[388:]).collect(), query_embedding)

    threshold = 40
    top_k = 5

    idx_below_threshold = np.argwhere(dist_arr.flatten() < threshold).flatten()
    idx_sorted = np.argsort(dist_arr[idx_below_threshold], axis=0).flatten()

    return idx_below_threshold[idx_sorted][:top_k]
