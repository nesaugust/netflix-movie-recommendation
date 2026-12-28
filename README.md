# Movie Recommendation App

Suggests films with similar plots and genres from a catalogue of 9,512 titles.

[Live app](https://netflix-movie-recommendation-i3cy5cdmd6ddufygcmkql4.streamlit.app/) · Python, scikit-learn, Streamlit

![App](dashboard.png)

*A personal project with a Netflix-inspired design. It is not affiliated with Netflix and does not use Netflix data.*

## 1. The problem

Most recommenders need a history of what each person watched. A new service, or a new visitor, has none.

**Question:** can useful suggestions come from the films' own descriptions?

## 2. The data

`clean_movies.csv` has 9,826 films released from 1902 to 2024, with title, plot overview, genres, language, popularity, votes and poster link.

## 3. Data cleaning

- Drop films without a title, overview or genre.
- Keep one film per title, choosing the one with the most votes. Remakes share a title, and the search box needs each to be unique. This leaves 9,512 films.
- Convert ratings, votes and popularity to numbers.
- **Rank "Top Rated" by weighted rating.** Sorting by average alone put a film with a single 10/10 vote first. Films with few votes are now pulled towards the overall average.

## 4. Data validation

`recommender.py` checks that titles are unique, every film has an overview and genre, ratings are between 0 and 10, and vote counts are not negative.

## 5. Modelling

1. Combine each film's overview and genres into one text.
2. Turn the text into numbers with TF-IDF, which gives more weight to distinctive words.
3. Return the films with the highest cosine similarity.

There are no user ratings, so true accuracy cannot be measured. As a stand-in, 1,000 films were tested on whether the top five suggestions share their genres:

<!-- RESULTS:START -->
| Method | Genre overlap of the top 5 (0–1) |
|---|---:|
| Random films | 0.139 |
| Plot text only (genres hidden from the model) | 0.273 |
| Plot + genre (used in the app; sees genres, so not a fair test) | 0.355 |
<!-- RESULTS:END -->

Plot text alone finds films with about twice the genre overlap of random picks, without being told the genres. This shows that the suggestions are related, not that people would enjoy them.

## 6. The final product

A Streamlit app with title search, filters for genre, rating and language, recommendations with similarity scores, trending and top-rated lists, and catalogue charts.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
python evaluate.py          # validate, evaluate, refresh this README
python -m pytest            # needs: pip install pytest
```

GitHub Actions repeats the evaluation and tests on every push.

```text
recommender.py          cleaning, validation, recommendations
evaluate.py             offline evaluation
app.py                  Streamlit app
reports/metrics.json    every result shown above
tests/                  data, recommender and app tests
```

## Limitations and next steps

- TF-IDF matches words, not meaning. "Toy Story" returns two sequels, but also "The 40 Year Old Virgin".
- Sentence embeddings would be the first improvement to test against this baseline.
- With real viewing data, the system could be judged on what people choose.

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
