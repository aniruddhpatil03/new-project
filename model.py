import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------- LOAD DATA --------
movies = pd.read_csv(os.path.join(BASE_DIR, "movies.csv"))
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)
movies.dropna(subset=['genres', 'title'], inplace=True)
movies.reset_index(drop=True, inplace=True)

movies['genres_raw'] = movies['genres'].str.replace(' ', '|', regex=False)

# -------- CONTENT SIMILARITY --------
vectorizer   = CountVectorizer()
genre_matrix = vectorizer.fit_transform(movies['genres'])
content_sim  = cosine_similarity(genre_matrix)

title_index = pd.Series(movies.index, index=movies['title']).to_dict()

# -------- RECOMMEND --------
# Returns plain DataFrame rows — app.py handles poster fetching via TMDB
def hybrid_recommend(movie_name):
    idx = title_index.get(movie_name)
    if idx is None:
        return []
    scores = list(enumerate(content_sim[idx]))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [movies.iloc[i[0]] for i in scores[1:7]]

# -------- SEARCH --------
def search_movies(query):
    mask = movies['title'].str.contains(query, case=False, na=False, regex=False)
    return movies[mask].head(5)['title'].tolist()

# -------- FILTER BY GENRE --------
def get_movies_by_genre(genre_string, limit=18):
    genres  = [g.strip() for g in genre_string.split('|')]
    pattern = '|'.join(genres)
    mask    = movies['genres_raw'].str.contains(pattern, case=False, na=False, regex=True)
    return [movies.iloc[i] for i in movies[mask].head(limit).index]

# -------- ALL MOVIES (for New & Popular) --------
def get_all_movies(limit=18):
    return [movies.iloc[i] for i in movies.head(limit).index]