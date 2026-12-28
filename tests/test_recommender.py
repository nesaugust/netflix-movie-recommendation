from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from recommender import Recommender, load_movies, validate, weighted_rating

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def movies():
    return load_movies()


def test_dataset_passes_every_check(movies):
    assert all(validate(movies).values())


def test_never_recommends_the_same_film_and_is_sorted(movies):
    picks = Recommender(movies).recommend("Toy Story", 5)
    assert len(picks) == 5
    assert "Toy Story" not in set(picks["Title"])
    assert picks["Similarity_Score"].is_monotonic_decreasing


def test_unknown_title_returns_nothing(movies):
    assert Recommender(movies).recommend("no such film").empty


def test_top_rated_is_not_decided_by_a_handful_of_votes(movies):
    best = movies.assign(score=weighted_rating(movies)).nlargest(10, "score")
    assert best["Vote_Count"].min() > 500


def test_app_runs():
    assert not AppTest.from_file(str(APP), default_timeout=60).run().exception
