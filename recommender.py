"""Movie data cleaning, validation and content-based recommendations.

Kept separate from the Streamlit app so it can be tested on its own.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = Path(__file__).resolve().parent / "clean_movies.csv"
REQUIRED = ["Title", "Overview", "Genre", "Popularity", "Vote_Count", "Vote_Average", "Original_Language"]


def load_movies(path: Path = DATA_PATH) -> pd.DataFrame:
    """Drop unusable rows and keep one entry per title (the most voted one)."""
    movies = pd.read_csv(path)
    missing = set(REQUIRED) - set(movies.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    movies = movies.dropna(subset=["Title", "Overview", "Genre"])
    for column in ("Popularity", "Vote_Count", "Vote_Average"):
        movies[column] = pd.to_numeric(movies[column], errors="coerce")
    # Remakes share a title; the search box needs titles to be unique.
    movies = movies.sort_values("Vote_Count", ascending=False, kind="stable")
    return movies.drop_duplicates("Title").sort_index().reset_index(drop=True)


def validate(movies: pd.DataFrame) -> dict[str, bool]:
    return {
        "titles are unique": movies["Title"].is_unique,
        "every movie has an overview and genre": bool(
            movies[["Overview", "Genre"]].apply(lambda c: c.str.strip().ne("")).all().all()
        ),
        "ratings are between 0 and 10": bool(movies["Vote_Average"].between(0, 10).all()),
        "vote counts are not negative": bool((movies["Vote_Count"] >= 0).all()),
    }


def genre_sets(movies: pd.DataFrame) -> list[set[str]]:
    return [{g.strip() for g in genres.split(",")} for genres in movies["Genre"]]


def weighted_rating(movies: pd.DataFrame, minimum_quantile: float = 0.75) -> pd.Series:
    """Pull ratings with few votes towards the average.

    Without this, a film with a single 10/10 vote is ranked first.
    """
    votes, rating = movies["Vote_Count"], movies["Vote_Average"]
    prior_votes = votes.quantile(minimum_quantile)
    return (votes * rating + prior_votes * rating.mean()) / (votes + prior_votes)


class Recommender:
    """TF-IDF on plot overview (plus genre), ranked by cosine similarity."""

    def __init__(self, movies: pd.DataFrame, use_genre: bool = True):
        text = movies["Overview"].str.lower()
        if use_genre:
            text = text + " " + movies["Genre"].str.lower()
        self.movies = movies
        self.matrix = TfidfVectorizer(stop_words="english", max_features=3000).fit_transform(text)
        self.position = pd.Series(movies.index, index=movies["Title"])

    def similar_positions(self, index: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        similarity = linear_kernel(self.matrix[index], self.matrix).ravel()
        similarity[index] = -1  # never recommend the same film
        top = similarity.argsort()[-count:][::-1]
        return top, similarity[top]

    def recommend(self, title: str, count: int = 5) -> pd.DataFrame:
        if title not in self.position:
            return self.movies.iloc[0:0].assign(Similarity_Score=[])
        top, similarity = self.similar_positions(int(self.position[title]), count)
        return self.movies.iloc[top].assign(Similarity_Score=similarity)
