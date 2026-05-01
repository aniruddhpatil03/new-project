from flask import Flask, render_template, request, jsonify
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import re, os, requests
from model import hybrid_recommend, search_movies, get_movies_by_genre, get_all_movies

load_dotenv()

app = Flask(__name__)

TMDB_API_KEY    = os.getenv("TMDB_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
TMDB_BASE       = "https://api.themoviedb.org/3"
YT_SEARCH_URL   = "https://www.googleapis.com/youtube/v3/search"

session  = requests.Session()
executor = ThreadPoolExecutor(max_workers=16)

# -------- IN-MEMORY CACHE (survives for life of server process) --------
poster_cache = {}   # title → poster URL
detail_cache = {}   # title → full detail dict

# -------- CLEAN TITLE --------
def clean_title(title):
    return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()

# -------- YOUTUBE TRAILER --------
def get_youtube_trailer(title):
    try:
        r     = session.get(YT_SEARCH_URL, params={
            "key": YOUTUBE_API_KEY, "q": f"{clean_title(title)} official trailer",
            "part": "snippet", "type": "video", "maxResults": 1, "videoEmbeddable": "true",
        }, timeout=5)
        items = r.json().get("items", [])
        if items:
            return items[0]["id"]["videoId"]
    except Exception:
        pass
    return ""

# -------- TMDB DETAILS --------
def get_tmdb_details(title):
    try:
        r       = session.get(f"{TMDB_BASE}/search/movie",
                              params={"api_key": TMDB_API_KEY, "query": clean_title(title)}, timeout=4)
        results = r.json().get("results", [])
        if not results:
            return {}
        m = results[0]
        return {
            "poster":   f"https://image.tmdb.org/t/p/w342{m['poster_path']}"    if m.get("poster_path")   else "",
            "backdrop": f"https://image.tmdb.org/t/p/w1280{m['backdrop_path']}" if m.get("backdrop_path") else "",
            "overview": m.get("overview", "No description available."),
            "rating":   round(m.get("vote_average", 0), 1),
            "year":     m.get("release_date", "")[:4] if m.get("release_date") else "",
        }
    except Exception:
        return {}

# -------- CACHED POSTER (fast on repeat visits) --------
def get_poster(title):
    if title in poster_cache:
        return poster_cache[title]
    url = get_tmdb_details(title).get("poster", "")
    poster_cache[title] = url
    return url

# -------- CACHED FULL DETAIL --------
def get_movie_details(title):
    if title in detail_cache:
        return detail_cache[title]
    tmdb_future        = executor.submit(get_tmdb_details, title)
    yt_future          = executor.submit(get_youtube_trailer, title)
    details            = tmdb_future.result()
    details["trailer"] = yt_future.result()
    detail_cache[title] = details
    return details

# -------- HELPERS --------
def get_field(r, field):
    if isinstance(r, dict): return r.get(field, "")
    return getattr(r, field, "")

def build_results(movie_rows):
    # Filter out already-cached titles to avoid redundant fetches
    titles  = [get_field(r, "title") for r in movie_rows]
    uncached = [t for t in titles if t not in poster_cache]

    # Fetch only uncached posters in parallel
    if uncached:
        fetched = list(executor.map(get_poster, uncached))
        for t, p in zip(uncached, fetched):
            poster_cache[t] = p

    return [
        {"title": get_field(r, "title"), "genres": get_field(r, "genres"), "poster": poster_cache.get(get_field(r, "title"), "")}
        for r in movie_rows
    ]

# -------- ROUTES --------
@app.route("/")
def home():
    return render_template("index.html", results=[], active="home", section_title="")

@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])
    return jsonify(search_movies(query))

@app.route("/recommend", methods=["POST"])
def recommend():
    movie = request.form.get("movie", "").strip()
    recs  = hybrid_recommend(movie)
    if not recs:
        return render_template("index.html", results=[], active="home",
                               section_title=f'No results found for "{movie}"')
    return render_template("index.html", results=build_results(recs),
                           active="home", section_title=f"Because you searched: {movie}")

@app.route("/movies")
def movies():
    rows = get_movies_by_genre("Action|Drama|Thriller|Crime|Romance", limit=18)
    return render_template("index.html", results=build_results(rows),
                           active="movies", section_title="Popular Movies")

@app.route("/tvshows")
def tvshows():
    rows = get_movies_by_genre("Animation|Children|Fantasy|Adventure", limit=18)
    return render_template("index.html", results=build_results(rows),
                           active="tvshows", section_title="TV Shows & Animations")

@app.route("/new")
def new_popular():
    rows = get_all_movies(limit=18)
    return render_template("index.html", results=build_results(rows),
                           active="new", section_title="New & Popular")

@app.route("/mylist")
def mylist():
    return render_template("index.html", results=[], active="mylist", section_title="My List")

@app.route("/movie-detail")
def movie_detail():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify({})
    return jsonify(get_movie_details(title))

if __name__ == "__main__":
    app.run(debug=True)