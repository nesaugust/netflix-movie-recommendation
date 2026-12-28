"""Check the recommender offline.

Run from the repository root:
    python evaluate.py

There are no user ratings, so real accuracy cannot be measured. As a proxy, the
model sees plot text only and is scored on how well its picks share genres it
was never shown, against picking films at random.
"""

import json
import re
from pathlib import Path

import numpy as np

from recommender import Recommender, genre_sets, load_movies, validate

ROOT = Path(__file__).resolve().parent
QUERIES, TOP = 1000, 5


def overlap(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def genre_overlap(recommender: Recommender, genres: list[set], queries: np.ndarray) -> float:
    scores = [
        overlap(genres[q], genres[pick])
        for q in queries
        for pick in recommender.similar_positions(q, TOP)[0]
    ]
    return float(np.mean(scores))


def main() -> None:
    movies = load_movies()
    checks = validate(movies)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Data validation failed.")

    rng = np.random.default_rng(42)
    genres = genre_sets(movies)
    queries = rng.choice(len(movies), QUERIES, replace=False)
    random_picks = rng.integers(0, len(movies), (QUERIES, TOP))
    report = {
        "movies": len(movies),
        "random": round(float(np.mean([
            overlap(genres[q], genres[p]) for q, row in zip(queries, random_picks, strict=True) for p in row
        ])), 3),
        "plot_only": round(genre_overlap(Recommender(movies, use_genre=False), genres, queries), 3),
        "plot_and_genre": round(genre_overlap(Recommender(movies), genres, queries), 3),
        "validation": checks,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    markdown = "\n".join([
        "| Method | Genre overlap of the top 5 (0–1) |", "|---|---:|",
        f"| Random films | {report['random']:.3f} |",
        f"| Plot text only (genres hidden from the model) | {report['plot_only']:.3f} |",
        f"| Plot + genre (used in the app; sees genres, so not a fair test) | {report['plot_and_genre']:.3f} |",
    ])
    readme = ROOT / "README.md"
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block,
                  readme.read_text(encoding="utf-8"), flags=re.DOTALL)
    readme.write_text(text, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
