"""Bridge between the Django ORM and the fastcf C++ ItemCF kernel.

The kernel only speaks CSR arrays, so this module owns the three jobs that
do not belong in C:

  * pull the rating triples out of MySQL in a single sorted query,
  * shift the 1-based MovieLens ids to 0-based indices and back,
  * keep the item-item model in the process, because rebuilding it costs
    hundreds of milliseconds while scoring a single user costs well under one.
"""

import logging
import threading
import time
from collections import namedtuple

import numpy as np
from django.db.models import Max

from movies.fastcf import fastcf
from movies.models import Movie, Rating, Review

logger = logging.getLogger(__name__)

# Neighbour list size kept per item. 50 is the sweet spot reported in the
# ItemCF literature: enough to keep niche matches, small enough to stay fast.
TOP_K = 50
MIN_SIM = 0.0

# Ratings are 1..5 stars, so 3 is the neutral point. Subtracting it is what
# turns a 1-star rating into a negative contribution, i.e. lets the model
# learn dislikes instead of only preferences.
RATING_OFFSET = 3.0

# Returned by every public helper: the Movie row plus the score that put it
# there, so a template can show why the item was recommended.
#
# `basis_*` describes the single neighbour that contributed most to the score:
# the movie the user rated, that rating, and the similarity between the two.
# Only recommend_for_user fills them in; similar_movies and popular_movies
# have no user vector to point at, so they keep the defaults.
Recommendation = namedtuple(
    "Recommendation",
    "movie score basis_movie basis_rating basis_sim",
    defaults=(None, None, None),
)

# The model is read-only once built, therefore it can be shared between
# threads without a lock; only the build itself needs one.
#
# `sim` is the C-side capsule holding the whole similarity matrix. The three
# numpy arrays are read-only views over the very same memory, so keeping them
# costs nothing; they are used for row queries such as similar_movies().
# The matrix dimension is not stored: len(row_ptr) - 1 already equals it.
Model = namedtuple("Model", "sim row_ptr col_idx data_list")

_lock = threading.Lock()
_model = None

# Guards the whole build, not just the assignment. A request that arrives while
# the startup warm-up is still running waits here and then reuses that model,
# instead of reading the million-row rating table a second time.
_build_lock = threading.Lock()


def _load_triples(n_items):
    """Read every rating as three flat arrays, ordered by user then movie.

    The kernel requires non-decreasing user indices, and `ratings.dat` order
    already satisfies it, so the ORDER BY below is the only thing standing
    between MySQL and a valid CSR. `iterator()` keeps the peak memory low by
    streaming rows instead of materialising a million model instances.
    """
    rows = []
    cols = []
    values = []
    qs = Rating.objects.order_by("user_id", "movie_id").values_list(
        "user_id", "movie_id", "rating"
    )
    for user_id, movie_id, rating in qs.iterator(chunk_size=50000):
        rows.append(user_id - 1)
        cols.append(movie_id - 1)
        values.append(float(rating))
    return _apply_reviews(
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(values, dtype=np.float32),
        n_items,
    )


def _review_triples():
    """The visitor submitted reviews, as flat arrays.

    This table is small (one row per user/movie pair typed on the site), so
    plain lists and a plain ORDER BY are enough; no chunked iterator needed.
    """
    rows = []
    cols = []
    values = []
    qs = Review.objects.order_by("user_id", "movie_id").values_list(
        "user_id", "movie_id", "rating"
    )
    for user_id, movie_id, rating in qs.iterator():
        rows.append(user_id - 1)
        cols.append(movie_id - 1)
        values.append(float(rating))
    return (
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(values, dtype=np.float32),
    )


def _apply_reviews(rows, cols, values, n_items):
    """Overlay reviews on the dataset triples, review wins on a shared cell.

    The dataset triples arrive already sorted by (user, movie), so their
    flattened key is monotonic and `searchsorted` can locate an override in
    log time instead of building a million-entry dict. Reviews that have no
    dataset counterpart are few, so appending them and re-sorting once is
    cheaper than interleaving during the scan.
    """
    r_rows, r_cols, r_values = _review_triples()
    if len(r_rows) == 0:
        return rows, cols, values

    stride = np.int64(n_items) + 1
    key = rows.astype(np.int64) * stride + cols
    r_key = r_rows.astype(np.int64) * stride + r_cols

    pos = np.searchsorted(key, r_key)
    hit = pos < len(key)
    hit[hit] = key[pos[hit]] == r_key[hit]

    values = values.copy()
    values[pos[hit]] = r_values[hit]

    fresh = ~hit
    if fresh.any():
        rows = np.concatenate((rows, r_rows[fresh]))
        cols = np.concatenate((cols, r_cols[fresh]))
        values = np.concatenate((values, r_values[fresh]))
        order = np.argsort(rows.astype(np.int64) * stride + cols, kind="stable")
        rows, cols, values = rows[order], cols[order], values[order]

    return (
        np.ascontiguousarray(rows, dtype=np.int32),
        np.ascontiguousarray(cols, dtype=np.int32),
        np.ascontiguousarray(values, dtype=np.float32),
    )


def _id_bounds():
    """Largest id seen on each axis, which is also the CSR dimension.

    Movie ids are sparse (ml-1m stops at 3952 while holding 3883 movies), so
    the dimension has to follow the maximum id, not the row count, otherwise
    the highest few ids would fall outside the matrix. Reviews are folded in
    for the same reason: a review on the newest id must not push that id
    outside the matrix.
    """
    max_user = Rating.objects.aggregate(m=Max("user_id"))["m"] or 0
    max_movie = Movie.objects.aggregate(m=Max("movie_id"))["m"] or 0
    review_user = Review.objects.aggregate(m=Max("user_id"))["m"] or 0
    review_movie = Review.objects.aggregate(m=Max("movie_id"))["m"] or 0
    return int(max(max_user, review_user)), int(max(max_movie, review_movie))


def build_model():
    """Build the item-item model from scratch and replace the cached one."""
    global _model

    n_users, n_items = _id_bounds()
    if n_users == 0 or n_items == 0:
        with _lock:
            _model = Model(
                None,
                np.zeros(1, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
            )
        return _model

    rows, cols, values = _load_triples(n_items)
    built = fastcf.ItemCF_Build(rows, cols, values, n_users, n_items, TOP_K, MIN_SIM)

    model = Model(
        built["sim"],
        built["row_ptr"],
        built["col_idx"],
        built["data_list"],
    )
    with _lock:
        _model = model

    # The dimension metadata only exists in a FASTCF_DEBUG build, so the log
    # line is the one place that consumes it
    if fastcf.DEBUG:
        logger.info(
            "fastcf debug build: %d x %d similarity matrix, %d non-zero entries",
            built["n_rows"],
            built["n_cols"],
            built["n_nonzero"],
        )

    return model


def get_model():
    """Return the cached model, building it on the first call.

    The outer lock is single-flight: whoever gets there first builds, everyone
    else waits for that same build. Without it the startup warm-up thread and
    the first request would both read the rating table, doubling the exact cost
    the warm-up exists to hide.
    """
    if _model is not None:
        return _model
    with _build_lock:
        if _model is not None:
            return _model
        return build_model()


def warmup():
    """Build the model now and report (elapsed seconds, matrix dimension).

    The dimension is `len(row_ptr) - 1` because row_ptr carries one offset per
    item plus the sentinel; it is what the `warmup` command prints.
    """
    started = time.perf_counter()
    model = get_model()
    return time.perf_counter() - started, len(model.row_ptr) - 1


def warmup_async():
    """Warm the model up on a background thread so process start stays instant.

    A daemon thread is the right lifetime here: if the process exits mid-build
    there is nobody left to serve, and the next process warms again anyway.
    """
    thread = threading.Thread(target=_warmup, name="itemcf-warmup", daemon=True)
    thread.start()
    return thread


def _warmup():
    """Build once at startup; a failure is logged, not fatal.

    A database hiccup at boot must not stop the server from coming up — the
    first request retries the build, and that request is the one that will
    surface the error to someone who can act on it.
    """
    try:
        elapsed, n_items = warmup()
    except Exception:
        logger.exception("ItemCF 预热失败，退回首个请求时构建")
        return
    logger.info(
        "ItemCF 预热完成：%d 部电影的相似度矩阵，耗时 %.0f ms",
        n_items,
        elapsed * 1000,
    )


def invalidate():
    """Drop the cached model so the next call rebuilds it.

    Call this after any write to the rating table; the management command
    that imports the dataset does, and so would a real rating form.
    """
    global _model
    with _lock:
        _model = None


def _movies_by_id(movie_ids):
    return {m.movie_id: m for m in Movie.objects.filter(movie_id__in=movie_ids)}


def recommend_for_user(user_id, top_n=10):
    """Recommend unseen movies for one user with ItemCF.

    Returns a list of Recommendation ordered from best to worst. An empty
    list means the user has no ratings yet (cold start), so the caller is
    expected to fall back to a popularity or genre-based list.
    """
    model = get_model()
    if model.sim is None or top_n <= 0:
        return []

    items, values = _user_vector(user_id)
    if items is None:
        return []

    pairs = fastcf.ItemCF_Recommend(
        model.sim,
        items,
        values,
        top_n,
        RATING_OFFSET,
    )

    movie_ids = [index + 1 for index, _ in pairs]
    lookup = _movies_by_id(movie_ids)
    explanations = _explanations(model, items, values, {index for index, _ in pairs})
    basis_lookup = _movies_by_id([basis + 1 for basis, _, _ in explanations.values()])

    results = []
    for index, score in pairs:
        movie = lookup.get(index + 1)
        if movie is None:
            continue
        basis, rating, sim = explanations.get(index, (None, None, None))
        results.append(
            Recommendation(
                movie,
                score,
                basis_lookup.get(basis + 1) if basis is not None else None,
                rating,
                sim,
            )
        )
    return results


def _explanations(model, items, values, wanted):
    """Find, for each wanted item, the rated movie that contributed most.

    The kernel computes score(j) = sum over rated i of sim(i, j) * (rating_i - 3).
    This replays the same arithmetic but keeps only the largest term per item,
    which is exactly what "because you rated X" has to name.

    It walks the rated rows rather than the recommended rows on purpose: the
    matrix keeps only the top_k neighbours per row, so sim(i, j) and sim(j, i)
    can disagree about being stored, and only the former is what the kernel
    actually summed.

    Returns {item index: (basis movie index, basis rating, similarity)}.
    """
    best = {}
    for k in range(len(items)):
        index = int(items[k])
        rating = float(values[k])
        delta = rating - RATING_OFFSET
        # A neutral or disliked rating never explains a positive score
        if delta <= 0.0:
            continue

        start = int(model.row_ptr[index])
        end = int(model.row_ptr[index + 1])
        for p in range(start, end):
            neighbour = int(model.col_idx[p])
            if neighbour not in wanted:
                continue
            sim = float(model.data_list[p])
            contribution = sim * delta
            current = best.get(neighbour)
            if current is None or contribution > current[3]:
                best[neighbour] = (index, rating, sim, contribution)

    return {index: (basis, rating, sim) for index, (basis, rating, sim, _) in best.items()}


def _user_vector(user_id):
    """The user profile the kernel scores against, review overrides rating.

    Keeping this in sync with `_apply_reviews` is what makes the rating form
    actually move the recommendations: a movie the visitor just rated here is
    both part of their taste vector and excluded from the candidate list.
    Without the override a review would only change the item-item matrix while
    leaving the user's own vector untouched, which looks like a no-op.
    """
    rated = {}
    qs = Rating.objects.filter(user_id=user_id).values_list("movie_id", "rating")
    for movie_id, rating in qs.iterator():
        rated[movie_id - 1] = float(rating)
    qs = Review.objects.filter(user_id=user_id).values_list("movie_id", "rating")
    for movie_id, rating in qs.iterator():
        rated[movie_id - 1] = float(rating)

    if not rated:
        return None, None
    return (
        np.fromiter(rated.keys(), dtype=np.int32, count=len(rated)),
        np.fromiter(rated.values(), dtype=np.float32, count=len(rated)),
    )


def similar_movies(movie_id, top_n=10):
    """Return the strongest ItemCF neighbours of one movie.

    This is the query side of the similarity matrix: no user ratings are
    involved, the neighbours come straight out of row `movie_id - 1`.
    """
    model = get_model()
    if model.sim is None:
        return []

    # row_ptr holds one offset per row plus the final sentinel
    n_items = len(model.row_ptr) - 1
    index = movie_id - 1
    if index < 0 or index >= n_items or top_n <= 0:
        return []

    start = int(model.row_ptr[index])
    end = int(model.row_ptr[index + 1])
    pairs = [
        (int(model.col_idx[p]) + 1, float(model.data_list[p]))
        for p in range(start, end)
    ][:top_n]

    lookup = _movies_by_id([mid for mid, _ in pairs])
    return [
        Recommendation(lookup[mid], score) for mid, score in pairs if mid in lookup
    ]


def popular_movies(genre_id=None, exclude_ids=(), top_n=10):
    """Fallback list for cold start: best rated movies, optionally by genre.

    A brand new user has no vector to score, so ItemCF cannot say anything
    about them. Showing the strongest average rating inside the genre they
    are looking at keeps the page useful instead of empty.
    """
    qs = Movie.objects.filter(rating_count__gte=50)
    if genre_id:
        qs = qs.filter(genres__id=genre_id)
    if exclude_ids:
        qs = qs.exclude(movie_id__in=list(exclude_ids))
    qs = qs.order_by("-rating_avg", "-rating_count")
    return [Recommendation(movie, movie.rating_avg) for movie in qs.distinct()[:top_n]]