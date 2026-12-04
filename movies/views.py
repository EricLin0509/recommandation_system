from django.core.paginator import Paginator
from django.db.models import Count
from django.shortcuts import get_object_or_404, render

from movies.models import Genre, MlUser, Movie, Rating

PAGE_SIZE = 20
POPULAR_LIMIT = 12
MIN_RATINGS = 50


def home(request):
    base = Movie.objects.filter(rating_count__gte=MIN_RATINGS).prefetch_related("genres")
    popular = base.order_by("-rating_count")[:POPULAR_LIMIT]
    top_rated = base.order_by("-rating_avg")[:POPULAR_LIMIT]
    latest = Rating.objects.select_related("movie").order_by("-timestamp")[:POPULAR_LIMIT]
    context = {
        "popular": popular,
        "top_rated": top_rated,
        "latest": latest,
        "movie_total": Movie.objects.count(),
        "rating_total": Rating.objects.count(),
        "user_total": MlUser.objects.count(),
    }
    return render(request, "movies/home.html", context)


def movie_list(request):
    keyword = request.GET.get("q", "").strip()
    genre_id = request.GET.get("genre", "").strip()
    movies = Movie.objects.prefetch_related("genres")
    if keyword:
        movies = movies.filter(title__icontains=keyword)
    if genre_id.isdigit():
        movies = movies.filter(genres__id=int(genre_id))
    movies = movies.distinct().order_by("-rating_count", "movie_id")
    paginator = Paginator(movies, PAGE_SIZE)
    page = paginator.get_page(request.GET.get("page"))
    context = {
        "page": page,
        "keyword": keyword,
        "genre_id": genre_id,
        "genres": Genre.objects.all(),
        "total": paginator.count,
    }
    return render(request, "movies/movie_list.html", context)


def movie_detail(request, movie_id):
    movie = get_object_or_404(Movie, pk=movie_id)
    distribution = (
        movie.ratings.values("rating").annotate(count=Count("id")).order_by("rating")
    )
    counts = {row["rating"]: row["count"] for row in distribution}
    total = sum(counts.values())
    bars = [
        {
            "star": star,
            "count": counts.get(star, 0),
            "percent": round(counts.get(star, 0) * 100 / total, 1) if total else 0,
        }
        for star in range(5, 0, -1)
    ]
    recent = movie.ratings.order_by("-timestamp")[:10]
    context = {
        "movie": movie,
        "bars": bars,
        "total": total,
        "recent": recent,
    }
    return render(request, "movies/movie_detail.html", context)