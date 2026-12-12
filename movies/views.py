from datetime import datetime, timezone as dt_timezone

from django.contrib import messages
from django.core.paginator import Paginator
from django.db.models import Exists, OuterRef
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.timezone import localtime
from django.views.decorators.http import require_POST

from movies import recommender
from movies.forms import ReviewForm
from movies.models import Genre, MlUser, Movie, Rating, Review

PAGE_SIZE = 20
POPULAR_LIMIT = 12
MIN_RATINGS = 50
SIMILAR_LIMIT = 8
DEMO_USER_ID = 1

# 首页的 ?user= 会写进 session，详情页提交评价时读回来，
# 这样"正在浏览的是哪位数据集用户"不会因为翻页丢掉。
SESSION_USER_KEY = "dataset_user_id"
REVIEW_LIMIT = 10


def _current_user_id(request):
    """当前页面扮演的数据集用户，缺省取 DEMO_USER_ID。"""
    raw = request.session.get(SESSION_USER_KEY)
    if isinstance(raw, int) and raw > 0:
        return raw
    return DEMO_USER_ID


def _rating_stats():
    """首页统计口径：数据集评分与本站评价合并计数，同一 (user, movie) 只算一条。

    合并规则和详情页 _merged_stats、建模侧 _apply_reviews 保持一致：站点评价
    覆盖数据集评分。所以覆盖已有评分时总数不变、全新用户首次评价时总数加一，
    这是"评分条数"该有的语义，而不是两张表直接相加（那会把覆盖关系算成两条）。

    同时返回本站评价条数，因为覆盖式提交不会改动总数，只有这个数字能让
    用户看到自己刚提交的那条确实落库了。
    """
    dataset = Rating.objects.count()
    site = Review.objects.annotate(
        in_dataset=Exists(
            Rating.objects.filter(
                user_id=OuterRef("user_id"), movie_id=OuterRef("movie_id")
            )
        )
    )
    site_total = site.count()
    site_new = site.filter(in_dataset=False).count()
    return dataset + site_new, site_total


def home(request):
    base = Movie.objects.filter(rating_count__gte=MIN_RATINGS).prefetch_related("genres")
    popular = base.order_by("-rating_count")[:POPULAR_LIMIT]
    top_rated = base.order_by("-rating_avg")[:POPULAR_LIMIT]
    latest = Rating.objects.select_related("movie").order_by("-timestamp")[:POPULAR_LIMIT]

    user_param = request.GET.get("user", "")
    user_id = int(user_param) if user_param.isdigit() else _current_user_id(request)
    if user_id <= 0:
        user_id = DEMO_USER_ID
    request.session[SESSION_USER_KEY] = user_id
    personalized = recommender.recommend_for_user(user_id, SIMILAR_LIMIT)
    personalized_fallback = not personalized
    if personalized_fallback:
        personalized = recommender.popular_movies(top_n=SIMILAR_LIMIT)

    rating_total, review_total = _rating_stats()

    context = {
        "popular": popular,
        "top_rated": top_rated,
        "latest": latest,
        "personalized": personalized,
        "personalized_fallback": personalized_fallback,
        "user_id": user_id,
        "movie_total": Movie.objects.count(),
        "rating_total": rating_total,
        "review_total": review_total,
        "user_total": MlUser.objects.count(),
    }
    return render(request, "movies/home.html", context)


def _page_window(page, radius=2):
    """分页条要显示的页码，None 代表省略号。

    195 页全铺出来会挤满一行，这里只给当前页左右各 2 页，并保留首末页，
    中间用省略号衔接——和设计稿里 "1 2 3 … 195" 的形式一致。
    """
    current = page.number
    last = page.paginator.num_pages
    low = max(1, current - radius)
    high = min(last, current + radius)

    items = []
    if low > 1:
        items.append(1)
        if low > 2:
            items.append(None)
    items.extend(range(low, high + 1))
    if high < last:
        if high < last - 1:
            items.append(None)
        items.append(last)
    return items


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
        "page_window": _page_window(page),
        "keyword": keyword,
        "genre_id": genre_id,
        "genres": Genre.objects.all(),
        "total": paginator.count,
    }
    return render(request, "movies/movie_list.html", context)


def _merged_stats(movie):
    """数据集评分与站点评价合并后的星级分布，同一用户以评价为准。

    详情页的"共 N 人评分"必须跟着新评价变，否则提交完数字纹丝不动，用户
    会以为没生效。合并规则和建模侧保持一致：同一 (user, movie) 以 Review
    覆盖 Rating，所以覆盖已有评分时人数不变、分布变化；全新用户评价时
    人数加一。返回 (分布, 合并人数, 合并均分, 数据集人数, 评价条数)。
    """
    dataset = {}
    for user_id, rating in movie.ratings.values_list("user_id", "rating"):
        dataset[user_id] = rating

    reviews = {}
    for user_id, rating in movie.reviews.values_list("user_id", "rating"):
        reviews[user_id] = rating

    merged = dict(dataset)
    merged.update(reviews)

    counts = {}
    for rating in merged.values():
        counts[rating] = counts.get(rating, 0) + 1

    total = len(merged)
    score_avg = (
        round(sum(star * n for star, n in counts.items()) / total, 1) if total else 0.0
    )
    return counts, total, score_avg, len(dataset), len(reviews)


def _recent_activity(movie, limit=10):
    """数据集最新评分与本站评价合到一起，按时间倒序，标注来源。

    分成两张表也能看，但"最近评分"里永远看不到刚提交的那条，同样是让
    人怀疑评价没落库。合并展示更直观，代价是要把 epoch 秒和 aware
    datetime 统一成同一种排序键。
    """
    entries = []
    for rating in movie.ratings.order_by("-timestamp")[:limit]:
        entries.append(
            (rating.timestamp, rating.user_id, rating.rating, "数据集")
        )
    for review in movie.reviews.order_by("-updated_at")[:limit]:
        entries.append(
            (review.updated_at.timestamp(), review.user_id, review.rating, "本站")
        )

    entries.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "user_id": user_id,
            "rating": rating,
            "source": source,
            "when": localtime(
                datetime.fromtimestamp(ts, dt_timezone.utc)
            ).strftime("%Y-%m-%d %H:%M"),
        }
        for ts, user_id, rating, source in entries[:limit]
    ]


def _detail_context(movie, user_id, form=None):
    """详情页上下文，详情视图与提交评价视图共用，避免两处各拼一份。"""
    counts, total, score_avg, dataset_total, review_total = _merged_stats(movie)
    bars = [
        {
            "star": star,
            "count": counts.get(star, 0),
            "percent": round(counts.get(star, 0) * 100 / total, 1) if total else 0,
        }
        for star in range(5, 0, -1)
    ]

    similar = recommender.similar_movies(movie.movie_id, SIMILAR_LIMIT)
    similar_fallback = not similar
    if similar_fallback:
        genre = movie.genres.first()
        similar = recommender.popular_movies(
            genre_id=genre.id if genre else None,
            exclude_ids=[movie.movie_id],
            top_n=SIMILAR_LIMIT,
        )

    my_review = Review.objects.filter(user_id=user_id, movie=movie).first()
    if form is None:
        form = ReviewForm(
            initial={
                "rating": my_review.rating if my_review else 5,
                "comment": my_review.comment if my_review else "",
            }
        )

    return {
        "movie": movie,
        "bars": bars,
        "total": total,
        "score_avg": score_avg,
        "star_pct": round(score_avg / 5 * 100, 1) if total else 0,
        "dataset_total": dataset_total,
        "review_total": review_total,
        "recent": _recent_activity(movie),
        "similar": similar,
        "similar_fallback": similar_fallback,
        "form": form,
        "my_review": my_review,
        "reviews": movie.reviews.order_by("-updated_at")[:REVIEW_LIMIT],
        "review_user_id": user_id,
    }


def movie_detail(request, movie_id):
    movie = get_object_or_404(Movie, pk=movie_id)
    context = _detail_context(movie, _current_user_id(request))
    return render(request, "movies/movie_detail.html", context)


@require_POST
def rate_movie(request, movie_id):
    """写入一条评价，然后作废模型缓存，让下次请求按新评分重建。

    评价落在 movies_review 而不是 movies_rating：前者是站点数据，后者是
    导入的 ml-1m，重新导入会清空后者，不能把用户输入混进去。建模时两者
    合并且评价优先，所以"覆盖"语义仍然成立。
    """
    movie = get_object_or_404(Movie, pk=movie_id)
    user_id = _current_user_id(request)

    if not MlUser.objects.filter(pk=user_id).exists():
        messages.error(
            request,
            "用户 %s 不在 ml-1m 数据集中，请先在首页切换到 1~%s 之间的用户"
            % (user_id, MlUser.objects.count()),
        )
        return redirect("movies:detail", movie_id=movie.movie_id)

    form = ReviewForm(request.POST)
    if not form.is_valid():
        context = _detail_context(movie, user_id, form)
        return render(request, "movies/movie_detail.html", context)

    rating = form.cleaned_data["rating"]
    Review.objects.update_or_create(
        user_id=user_id,
        movie=movie,
        defaults={"rating": rating, "comment": form.cleaned_data["comment"]},
    )
    recommender.invalidate()

    messages.success(
        request,
        "已提交对《%s》的 %d 星评价，推荐模型已按新评分重建" % (movie.title, rating),
    )
    return redirect("movies:detail", movie_id=movie.movie_id)