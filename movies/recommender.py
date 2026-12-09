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
from collections import namedtuple

import numpy as np
from django.db.models import Max

from movies.fastcf import fastcf
from movies.models import Movie, Rating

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
Recommendation = namedtuple("Recommendation", "movie score")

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


def _load_triples():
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
    return (
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(values, dtype=np.float32),
    )


def _id_bounds():
    """Largest id seen on each axis, which is also the CSR dimension.

    Movie ids are sparse (ml-1m stops at 3952 while holding 3883 movies), so
    the dimension has to follow the maximum id, not the row count, otherwise
    the highest few ids would fall outside the matrix.
    """
    max_user = Rating.objects.aggregate(m=Max("user_id"))["m"] or 0
    max_movie = Movie.objects.aggregate(m=Max("movie_id"))["m"] or 0
    return int(max_user), int(max_movie)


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

    rows, cols, values = _load_triples()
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
    """Return the cached model, building it on the first call."""
    if _model is not None:
        return _model
    return build_model()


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

    rated = list(
        Rating.objects.filter(user_id=user_id).values_list("movie_id", "rating")
    )
    if not rated:
        return []

    items = np.asarray([movie_id - 1 for movie_id, _ in rated], dtype=np.int32)
    values = np.asarray([float(rating) for _, rating in rated], dtype=np.float32)

    pairs = fastcf.ItemCF_Recommend(
        model.sim,
        items,
        values,
        top_n,
        RATING_OFFSET,
    )

    movie_ids = [index + 1 for index, _ in pairs]
    lookup = _movies_by_id(movie_ids)
    return [
        Recommendation(lookup[index + 1], score)
        for index, score in pairs
        if index + 1 in lookup
    ]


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