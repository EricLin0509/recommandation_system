"""movies 应用回归测试。

覆盖四个最容易回归的点：
  1. 推荐器对无评分用户的冷启动回退：不能报错，也不能把首页推成空列表。
  2. 列表页 q / genre / page 三个参数的自由组合与空结果。
  3. 提交评价后模型缓存失效，以及"再次提交覆盖上一次"的语义。
  4. 详情页把数据集评分与本站评价合并统计，同一用户以本站评价为准。

books / movies 两个应用不维护迁移文件，测试库由 Django 的 run_syncdb 直接从
models 建表，因此这里不依赖 ml-1m，所有数据都在 setUp 里现造。模型缓存是
模块级全局变量，会跨用例存活，所以涉及推荐的用例在 setUp / tearDown 里都
调用 invalidate()。
"""

from io import StringIO

from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse

from movies import recommender, views
from movies.models import Genre, MlUser, Movie, Rating, Review
from movies.views import PAGE_SIZE, PROFILE_PAGE_SIZE, SESSION_USER_KEY


class MovieDataMixin:
    """造数小工具，避免每个用例重复写五六个字段的样板。"""

    def make_movie(self, movie_id, title, year=2000, rating_count=100, rating_avg=4.0, genres=()):
        movie = Movie.objects.create(
            movie_id=movie_id,
            title=title,
            year=year,
            rating_count=rating_count,
            rating_avg=rating_avg,
        )
        for name in genres:
            genre, _ = Genre.objects.get_or_create(name=name)
            movie.genres.add(genre)
        return movie

    def make_user(self, user_id):
        return MlUser.objects.create(
            user_id=user_id, gender="M", age=25, occupation=0, zip_code="10000"
        )

    def rate(self, user_id, movie, rating, timestamp=0):
        return Rating.objects.create(
            user_id=user_id, movie=movie, rating=rating, timestamp=timestamp
        )


class RecommenderTests(MovieDataMixin, TestCase):
    """ItemCF 的冷启动与候选过滤。

    评分分布刻意造出共现：用户 2 同时评过电影 1 和 3，于是对评过 1 的用户 1
    来说，电影 3 是唯一可达的候选（电影 2 已被排除）。
    """

    def setUp(self):
        recommender.invalidate()
        self.movies = {
            mid: self.make_movie(mid, "Movie %d" % mid, rating_count=100 + mid)
            for mid in range(1, 7)
        }
        self.rate(1, self.movies[1], 5)
        self.rate(1, self.movies[2], 4)
        self.rate(2, self.movies[1], 5)
        self.rate(2, self.movies[2], 5)
        self.rate(2, self.movies[3], 5)
        self.rate(3, self.movies[2], 4)
        self.rate(3, self.movies[3], 5)
        self.rate(4, self.movies[3], 5)
        self.rate(4, self.movies[4], 4)

    def tearDown(self):
        recommender.invalidate()

    def test_user_without_ratings_returns_empty_list(self):
        self.assertEqual(recommender.recommend_for_user(9999, 5), [])

    def test_user_with_ratings_gets_positive_scores(self):
        results = recommender.recommend_for_user(1, 5)
        self.assertTrue(results)
        self.assertTrue(all(item.score > 0 for item in results))

    def test_recommendation_excludes_already_rated_movies(self):
        results = recommender.recommend_for_user(1, 5)
        rated = set(Rating.objects.filter(user_id=1).values_list("movie_id", flat=True))
        self.assertFalse(rated.intersection(item.movie.movie_id for item in results))

    def test_reachable_neighbour_is_recommended_with_explanation(self):
        results = recommender.recommend_for_user(1, 5)
        self.assertEqual([item.movie.movie_id for item in results], [3])
        self.assertIsNotNone(results[0].basis_movie)
        self.assertIn(results[0].basis_movie.movie_id, (1, 2))


class PopularFallbackTests(MovieDataMixin, TestCase):
    """Popular 基线：冷启动时按均分排序，并遵守类别与排除条件。"""

    def setUp(self):
        recommender.invalidate()
        self.drama = self.make_movie(
            1, "Drama One", rating_avg=4.8, rating_count=100, genres=["Drama"]
        )
        self.comedy = self.make_movie(
            2, "Comedy One", rating_avg=4.6, rating_count=100, genres=["Comedy"]
        )
        self.other_drama = self.make_movie(
            3, "Drama Two", rating_avg=4.4, rating_count=100, genres=["Drama"]
        )
        self.rare = self.make_movie(
            4, "Drama Rare", rating_avg=4.9, rating_count=10, genres=["Drama"]
        )

    def test_filters_by_genre_and_min_rating_count(self):
        genre_id = Genre.objects.get(name="Drama").id
        results = recommender.popular_movies(genre_id=genre_id, top_n=5)
        self.assertEqual([item.movie.movie_id for item in results], [1, 3])

    def test_excludes_given_movie_ids(self):
        results = recommender.popular_movies(exclude_ids=[1], top_n=5)
        self.assertNotIn(1, [item.movie.movie_id for item in results])


class HomeColdStartTests(MovieDataMixin, TestCase):
    """首页：无历史用户回退到 Popular，有历史用户保持个性化列表。"""

    def setUp(self):
        recommender.invalidate()
        for mid in range(1, 4):
            self.make_movie(
                mid, "Popular %d" % mid, rating_avg=5.0 - mid * 0.1, rating_count=100 + mid
            )
        self.rate(1, Movie.objects.get(movie_id=1), 5)
        self.rate(1, Movie.objects.get(movie_id=2), 4)
        self.rate(2, Movie.objects.get(movie_id=1), 5)
        self.rate(2, Movie.objects.get(movie_id=3), 4)
        self.make_user(1)
        self.make_user(2)

    def tearDown(self):
        recommender.invalidate()

    def test_falls_back_to_popular_for_user_without_history(self):
        response = self.client.get(reverse("home"), {"user": 9999})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context["personalized_fallback"])
        self.assertEqual(response.context["user_id"], 9999)
        self.assertTrue(response.context["personalized"])
        self.assertEqual(self.client.session[SESSION_USER_KEY], 9999)

    def test_keeps_personalized_list_for_user_with_history(self):
        response = self.client.get(reverse("home"), {"user": 1})
        self.assertFalse(response.context["personalized_fallback"])
        self.assertEqual(
            [item.movie.movie_id for item in response.context["personalized"]], [3]
        )

    def test_invalid_user_param_falls_back_to_session_user(self):
        session = self.client.session
        session[SESSION_USER_KEY] = 2
        session.save()
        response = self.client.get(reverse("home"), {"user": "abc"})
        self.assertEqual(response.context["user_id"], 2)


class MovieListFilterTests(MovieDataMixin, TestCase):
    """列表页：q / genre 单独与组合使用。"""

    def setUp(self):
        recommender.invalidate()
        self.make_movie(1, "Alpha Drama", rating_count=200, genres=["Drama"])
        self.make_movie(2, "Alpha Comedy", rating_count=150, genres=["Comedy"])
        self.make_movie(3, "Beta Drama", rating_count=100, genres=["Drama"])
        self.make_movie(4, "Beta Comedy", rating_count=50, genres=["Comedy"])

    def test_keyword_filter(self):
        response = self.client.get(reverse("movies:list"), {"q": "Alpha"})
        ids = [movie.movie_id for movie in response.context["page"].object_list]
        self.assertEqual(sorted(ids), [1, 2])

    def test_genre_filter(self):
        genre_id = Genre.objects.get(name="Drama").id
        response = self.client.get(reverse("movies:list"), {"genre": genre_id})
        ids = [movie.movie_id for movie in response.context["page"].object_list]
        self.assertEqual(sorted(ids), [1, 3])

    def test_keyword_and_genre_combined(self):
        genre_id = Genre.objects.get(name="Drama").id
        response = self.client.get(
            reverse("movies:list"), {"q": "Alpha", "genre": genre_id}
        )
        ids = [movie.movie_id for movie in response.context["page"].object_list]
        self.assertEqual(ids, [1])

    def test_no_match_reports_empty_state(self):
        response = self.client.get(reverse("movies:list"), {"q": "NoSuchMovie"})
        self.assertEqual(response.context["total"], 0)
        self.assertEqual(list(response.context["page"].object_list), [])
        self.assertEqual(response.context["keyword"], "NoSuchMovie")


class MovieListPaginationTests(MovieDataMixin, TestCase):
    """列表页分页：第二页余数、越界页码、以及与 q + genre 的组合。"""

    def setUp(self):
        recommender.invalidate()
        for mid in range(1, 24):
            self.make_movie(
                mid, "Drama Movie %02d" % mid, rating_count=100 - mid, genres=["Drama"]
            )
        self.make_movie(30, "Comedy Movie", rating_count=200, genres=["Comedy"])
        self.drama_id = Genre.objects.get(name="Drama").id

    def test_second_page_holds_remaining_rows(self):
        response = self.client.get(reverse("movies:list"), {"page": 2})
        page = response.context["page"]
        self.assertEqual(page.number, 2)
        self.assertEqual(len(page.object_list), 4)
        self.assertEqual(response.context["page_window"], [1, 2])

    def test_first_page_is_full(self):
        response = self.client.get(reverse("movies:list"))
        self.assertEqual(len(response.context["page"].object_list), PAGE_SIZE)

    def test_out_of_range_page_falls_back_to_last(self):
        response = self.client.get(reverse("movies:list"), {"page": 99})
        self.assertEqual(response.context["page"].number, 2)

    def test_keyword_genre_and_page_combined(self):
        response = self.client.get(
            reverse("movies:list"),
            {"q": "Drama", "genre": self.drama_id, "page": 2},
        )
        ids = [movie.movie_id for movie in response.context["page"].object_list]
        self.assertEqual(sorted(ids), [21, 22, 23])


class DetailMergeStatsTests(MovieDataMixin, TestCase):
    """详情页统计：数据集评分与本站评价合并，同一用户以评价为准。"""

    def setUp(self):
        recommender.invalidate()
        self.movie = self.make_movie(
            1, "Toy Story", rating_count=60, rating_avg=4.0, genres=["Animation"]
        )
        self.make_user(1)
        self.make_user(2)
        self.rate(1, self.movie, 5)
        self.rate(2, self.movie, 4)

    def tearDown(self):
        recommender.invalidate()

    def test_dataset_only(self):
        counts, total, avg, dataset_total, review_total = views._merged_stats(self.movie)
        self.assertEqual(counts, {5: 1, 4: 1})
        self.assertEqual((total, avg, dataset_total, review_total), (2, 4.5, 2, 0))

    def test_review_overrides_existing_dataset_rating(self):
        Review.objects.create(user_id=1, movie=self.movie, rating=3)
        counts, total, avg, dataset_total, review_total = views._merged_stats(self.movie)
        self.assertEqual(counts, {3: 1, 4: 1})
        self.assertEqual((total, avg, dataset_total, review_total), (2, 3.5, 2, 1))

    def test_review_from_new_user_adds_one_to_total(self):
        Review.objects.create(user_id=3, movie=self.movie, rating=5)
        counts, total, avg, dataset_total, review_total = views._merged_stats(self.movie)
        self.assertEqual(counts, {5: 2, 4: 1})
        self.assertEqual((total, avg, dataset_total, review_total), (3, 4.7, 2, 1))

    def test_detail_page_shows_merged_total(self):
        Review.objects.create(user_id=3, movie=self.movie, rating=5)
        response = self.client.get(reverse("movies:detail", args=[self.movie.movie_id]))
        self.assertEqual(response.context["total"], 3)
        self.assertEqual(response.context["dataset_total"], 2)
        self.assertEqual(response.context["review_total"], 1)


class RateMovieTests(MovieDataMixin, TestCase):
    """提交评价：落库、覆盖、表单校验、用户校验，以及模型缓存失效。"""

    def setUp(self):
        recommender.invalidate()
        self.movie = self.make_movie(
            1, "Toy Story", rating_count=60, rating_avg=4.0, genres=["Animation"]
        )
        self.make_user(1)
        self.rate(1, self.movie, 5)
        session = self.client.session
        session[SESSION_USER_KEY] = 1
        session.save()

    def tearDown(self):
        recommender.invalidate()

    def rate_url(self):
        return reverse("movies:rate", args=[self.movie.movie_id])

    def detail_url(self):
        return reverse("movies:detail", args=[self.movie.movie_id])

    def test_post_creates_review_and_redirects(self):
        response = self.client.post(self.rate_url(), {"rating": 4, "comment": "不错"})
        self.assertRedirects(response, self.detail_url())
        review = Review.objects.get(user_id=1, movie=self.movie)
        self.assertEqual((review.rating, review.comment), (4, "不错"))

    def test_post_drops_cached_model(self):
        recommender.get_model()
        self.assertIsNotNone(recommender._model)
        self.client.post(self.rate_url(), {"rating": 4, "comment": ""})
        self.assertIsNone(recommender._model)

    def test_second_post_overwrites_instead_of_duplicating(self):
        self.client.post(self.rate_url(), {"rating": 4})
        self.client.post(self.rate_url(), {"rating": 2})
        self.assertEqual(Review.objects.filter(user_id=1, movie=self.movie).count(), 1)
        self.assertEqual(Review.objects.get(user_id=1, movie=self.movie).rating, 2)

    def test_invalid_rating_is_rejected_without_writing(self):
        response = self.client.post(self.rate_url(), {"rating": 6})
        self.assertEqual(response.status_code, 200)
        self.assertIn("rating", response.context["form"].errors)
        self.assertFalse(Review.objects.filter(user_id=1, movie=self.movie).exists())

    def test_unknown_user_is_rejected(self):
        session = self.client.session
        session[SESSION_USER_KEY] = 9999
        session.save()
        response = self.client.post(self.rate_url(), {"rating": 5})
        self.assertRedirects(response, self.detail_url())
        self.assertFalse(Review.objects.filter(user_id=9999).exists())

    def test_get_is_not_allowed(self):
        self.assertEqual(self.client.get(self.rate_url()).status_code, 405)


class MyRecommendationsPageTests(MovieDataMixin, TestCase):
    """我的推荐页：个性化列表、冷启动回退、切换用户写回 session。"""

    def setUp(self):
        recommender.invalidate()
        for mid in range(1, 4):
            self.make_movie(
                mid, "Popular %d" % mid, rating_avg=5.0 - mid * 0.1, rating_count=100 + mid
            )
        self.rate(1, Movie.objects.get(movie_id=1), 5)
        self.rate(1, Movie.objects.get(movie_id=2), 4)
        self.rate(2, Movie.objects.get(movie_id=1), 5)
        self.rate(2, Movie.objects.get(movie_id=3), 4)
        self.make_user(1)
        self.make_user(2)

    def tearDown(self):
        recommender.invalidate()

    def test_personalized_list_for_user_with_history(self):
        response = self.client.get(reverse("movies:my_recommendations"), {"user": 1})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["fallback"])
        self.assertEqual(
            [item.movie.movie_id for item in response.context["recommendations"]], [3]
        )
        self.assertEqual(response.context["rated_total"], 2)

    def test_cold_start_falls_back_to_popular(self):
        response = self.client.get(reverse("movies:my_recommendations"), {"user": 9999})
        self.assertTrue(response.context["fallback"])
        self.assertEqual(len(response.context["recommendations"]), 3)

    def test_user_switch_is_written_to_session(self):
        self.client.get(reverse("movies:my_recommendations"), {"user": 2})
        self.assertEqual(self.client.session[SESSION_USER_KEY], 2)


class UserProfilePageTests(MovieDataMixin, TestCase):
    """用户档案：评分概况、类别分布、历史评分与分页。"""

    def setUp(self):
        recommender.invalidate()
        self.movies = {
            1: self.make_movie(1, "Alpha Drama", rating_count=100, genres=["Drama"]),
            2: self.make_movie(2, "Beta Comedy", rating_count=100, genres=["Comedy"]),
            3: self.make_movie(
                3, "Gamma Drama Comedy", rating_count=100, genres=["Drama", "Comedy"]
            ),
        }
        self.make_user(1)
        self.rate(1, self.movies[1], 5, timestamp=1000)
        self.rate(1, self.movies[2], 4, timestamp=2000)
        self.rate(1, self.movies[3], 3, timestamp=3000)

    def tearDown(self):
        recommender.invalidate()

    def profile_url(self):
        return reverse("movies:user_profile")

    def test_rating_overview(self):
        response = self.client.get(self.profile_url(), {"user": 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["total"], 3)
        self.assertEqual(response.context["score_avg"], 4.0)
        self.assertEqual(
            [bar["count"] for bar in response.context["bars"]], [1, 1, 1, 0, 0]
        )

    def test_genre_distribution_counts_multi_genre_movies(self):
        response = self.client.get(self.profile_url(), {"user": 1})
        genres = {item["name"]: item for item in response.context["genres"]}
        self.assertEqual(genres["Drama"]["count"], 2)
        self.assertEqual(genres["Comedy"]["count"], 2)
        self.assertEqual(genres["Drama"]["percent"], 50.0)

    def test_history_is_sorted_by_time_desc(self):
        response = self.client.get(self.profile_url(), {"user": 1})
        ids = [item["movie"].movie_id for item in response.context["page"].object_list]
        self.assertEqual(ids, [3, 2, 1])

    def test_review_overrides_dataset_rating_without_adding_a_row(self):
        Review.objects.create(user_id=1, movie=self.movies[1], rating=2)
        response = self.client.get(self.profile_url(), {"user": 1})
        self.assertEqual(response.context["total"], 3)
        self.assertEqual(response.context["score_avg"], 3.0)
        row = next(
            item
            for item in response.context["page"].object_list
            if item["movie"].movie_id == 1
        )
        self.assertEqual((row["rating"], row["source"]), (2, "本站"))

    def test_long_history_is_paginated(self):
        for mid in range(10, 10 + PROFILE_PAGE_SIZE + 5):
            self.rate(1, self.make_movie(mid, "Extra %d" % mid), 5, timestamp=10000 + mid)
        response = self.client.get(self.profile_url(), {"user": 1})
        self.assertEqual(response.context["page"].paginator.num_pages, 2)
        self.assertEqual(len(response.context["page"].object_list), PROFILE_PAGE_SIZE)
        response = self.client.get(self.profile_url(), {"user": 1, "page": 2})
        self.assertEqual(len(response.context["page"].object_list), 8)

    def test_unknown_user_returns_404(self):
        response = self.client.get(self.profile_url(), {"user": 9999})
        self.assertEqual(response.status_code, 404)


class SearchEmptyStateTests(MovieDataMixin, TestCase):
    """搜索无结果时页面要说明查了什么，并给出下一步动作。"""

    def setUp(self):
        recommender.invalidate()
        self.make_movie(1, "Alpha Drama", rating_count=100, genres=["Drama"])

    def test_empty_state_names_the_keyword(self):
        response = self.client.get(reverse("movies:list"), {"q": "Zzz"})
        self.assertContains(response, "没有找到与「Zzz」匹配的电影")
        self.assertContains(response, "清除筛选")

    def test_table_is_replaced_by_empty_state(self):
        response = self.client.get(reverse("movies:list"), {"q": "Zzz"})
        self.assertNotContains(response, "评分人数")


class WarmupCommandTests(MovieDataMixin, TestCase):
    """warmup 命令：预热后模型可直接用，空库不能假装成功。"""

    def setUp(self):
        recommender.invalidate()

    def tearDown(self):
        recommender.invalidate()

    def test_builds_model_and_reports_matrix_size(self):
        self.make_movie(1, "Movie 1")
        self.make_movie(2, "Movie 2")
        self.rate(1, Movie.objects.get(movie_id=1), 5)
        self.rate(1, Movie.objects.get(movie_id=2), 4)

        out = StringIO()
        call_command("warmup", stdout=out)
        self.assertIn("预热完成", out.getvalue())
        self.assertIn("2 x 2", out.getvalue())
        self.assertIsNotNone(recommender.get_model().sim)

    def test_empty_table_is_reported_not_silently_warmed(self):
        out = StringIO()
        call_command("warmup", stdout=out)
        self.assertIn("跳过预热", out.getvalue())