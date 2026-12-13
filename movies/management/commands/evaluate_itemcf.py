"""离线效果评测：留一法 Precision@K / Recall@K / NDCG@K，对照 Popular 基线。

用法:
    python3 manage.py evaluate_itemcf
    python3 manage.py evaluate_itemcf --users 500
    python3 manage.py evaluate_itemcf --k 5,10,20

口径:
  * 只读 movies_rating（ml-1m 数据集），站点评价不参与，保证每次评测的测试集固定。
  * 留一法：每个用户留出 timestamp 最大的那条评分作测试项，其余作训练集。
  * 模型在训练集上重建，测试项不进入相似度矩阵，因此不存在泄漏。
  * ItemCF 与 Popular 用同一套候选过滤：排除该用户在训练集里已评分的电影。

Popular 基线是"训练集里被评分次数最多的电影"，这是推荐系统论文里最常见的
非个性化对照，用来回答"这个 ItemCF 到底比直接推热门强多少"。
"""

import math
import time

import numpy as np
from django.core.management.base import BaseCommand

from movies.fastcf import fastcf
from movies.models import Rating

# 与 movies/recommender.py 保持一致：邻居数 50、评分离散中心 3
TOP_K = 50
OFFSET = 3.0


def load_triples():
    """按 (user, timestamp, movie) 排序取出全部评分，转成四个 numpy 数组。

    排序键里带 timestamp 是为了后面留一法取"最近一条"时，同一用户的记录
    已经按时间排好，不需要再逐用户排序。
    """
    qs = Rating.objects.order_by("user_id", "timestamp", "movie_id").values_list(
        "user_id", "movie_id", "rating", "timestamp"
    )
    users, movies, ratings, times = [], [], [], []
    for user_id, movie_id, rating, timestamp in qs.iterator(chunk_size=50000):
        users.append(user_id)
        movies.append(movie_id)
        ratings.append(float(rating))
        times.append(timestamp)
    return (
        np.asarray(users, dtype=np.int32),
        np.asarray(movies, dtype=np.int32),
        np.asarray(ratings, dtype=np.float32),
        np.asarray(times, dtype=np.int64),
    )


def leave_one_out(users, movies, ratings, times):
    """每个用户留出最近一条评分，返回 (训练掩码, 测试项在原始数组里的下标)。

    lexsort 的最后一个键是主键，所以 (movies, times, users) 等价于
    "先按用户、再按时间、最后按电影"排序；同秒同片时用电影 id 兜底，
    保证每次运行留出的都是同一条，评测结果可复现。
    """
    order = np.lexsort((movies, times, users))
    sorted_users = users[order]
    last = np.r_[np.flatnonzero(sorted_users[1:] != sorted_users[:-1]), len(sorted_users) - 1]
    test_pos = order[last]

    train_mask = np.ones(len(users), dtype=bool)
    train_mask[test_pos] = False
    return train_mask, test_pos


def popularity_order(train_movies, n_items):
    """训练集里按评分次数降序排好的电影下标，次数相同按 id 升序。"""
    counts = np.bincount(train_movies, minlength=n_items)
    return np.lexsort((np.arange(n_items), -counts))


def rank_of(target, candidates):
    """目标在候选列表里的 1-based 排名，不在列表里返回 None。"""
    for position, item in enumerate(candidates, 1):
        if item == target:
            return position
    return None


class Command(BaseCommand):
    help = "留一法离线评测 ItemCF 的 Precision@K / Recall@K / NDCG@K，并对照 Popular 基线"

    def add_arguments(self, parser):
        parser.add_argument(
            "--k", default="10,20,50", help="评测的 K 列表，逗号分隔，默认 10,20,50"
        )
        parser.add_argument(
            "--users", type=int, default=0, help="只评测前 N 个用户，0 表示全部"
        )

    def handle(self, *args, **options):
        k_list = sorted({int(part) for part in options["k"].split(",") if part.strip()})
        if not k_list or k_list[0] <= 0:
            self.stderr.write("--k 必须是正整数列表")
            return

        users, movies, ratings, times = load_triples()
        if len(users) == 0:
            self.stderr.write("movies_rating 为空，先运行 import_ml1m")
            return

        n_users = int(users.max())
        n_items = int(movies.max())
        train_mask, test_pos = leave_one_out(users, movies, ratings, times)

        if options["users"] > 0:
            test_pos = test_pos[np.argsort(users[test_pos])][: options["users"]]

        train_users = users[train_mask] - 1
        train_movies = movies[train_mask] - 1
        train_ratings = ratings[train_mask]
        order = np.lexsort((train_movies, train_users))
        train_users = train_users[order]
        train_movies = train_movies[order]
        train_ratings = train_ratings[order]

        started = time.perf_counter()
        built = fastcf.ItemCF_Build(
            train_users, train_movies, train_ratings, n_users, n_items, TOP_K, 0.0
        )
        build_ms = (time.perf_counter() - started) * 1000.0
        sim = built["sim"]

        max_k = max(k_list)
        pop_order = popularity_order(train_movies, n_items)

        itemcf_hits = {k: 0 for k in k_list}
        itemcf_ndcg = {k: 0.0 for k in k_list}
        popular_hits = {k: 0 for k in k_list}
        popular_ndcg = {k: 0.0 for k in k_list}

        evaluated = 0
        skipped = 0
        query_started = time.perf_counter()
        for position in test_pos:
            user = int(users[position]) - 1
            target = int(movies[position]) - 1

            left = int(np.searchsorted(train_users, user, side="left"))
            right = int(np.searchsorted(train_users, user, side="right"))
            if left == right:
                # 只有一个评分的用户，留出后训练集为空，ItemCF 无从下手
                skipped += 1
                continue

            rated_items = train_movies[left:right]
            rated_values = train_ratings[left:right]
            pairs = fastcf.ItemCF_Recommend(sim, rated_items, rated_values, max_k, OFFSET)
            itemcf_rank = rank_of(target, (index for index, _ in pairs))

            allowed = np.ones(n_items, dtype=bool)
            allowed[rated_items] = False
            popular_rank = rank_of(target, pop_order[allowed[pop_order]])

            for k in k_list:
                if itemcf_rank is not None and itemcf_rank <= k:
                    itemcf_hits[k] += 1
                    itemcf_ndcg[k] += 1.0 / math.log2(itemcf_rank + 1)
                if popular_rank is not None and popular_rank <= k:
                    popular_hits[k] += 1
                    popular_ndcg[k] += 1.0 / math.log2(popular_rank + 1)
            evaluated += 1
        query_s = time.perf_counter() - query_started

        self.stdout.write("数据      %d 条评分 / %d 用户 / %d 电影" % (len(users), n_users, n_items))
        self.stdout.write(
            "留一法    训练 %d 条，测试 %d 条（评测 %d 用户，跳过 %d）"
            % (len(train_users), len(test_pos), evaluated, skipped)
        )
        self.stdout.write("建模型    %.1f ms（top_k=%d 邻居）" % (build_ms, TOP_K))
        self.stdout.write(
            "查询      %.2f s，单用户 %.3f ms"
            % (query_s, query_s * 1000.0 / max(evaluated, 1))
        )
        self.stdout.write("")
        self.stdout.write(
            "  K   ItemCF HR   ItemCF P   ItemCF NDCG   Popular HR   Popular P   Popular NDCG   NDCG 提升"
        )
        for k in k_list:
            hr = itemcf_hits[k] / evaluated
            precision = itemcf_hits[k] / (evaluated * k)
            ndcg = itemcf_ndcg[k] / evaluated
            pop_hr = popular_hits[k] / evaluated
            pop_precision = popular_hits[k] / (evaluated * k)
            pop_ndcg = popular_ndcg[k] / evaluated
            lift = ndcg / pop_ndcg if pop_ndcg else float("inf")
            self.stdout.write(
                "%3d   %9.4f   %8.4f   %11.4f   %10.4f   %9.4f   %12.4f   %8.2fx"
                % (k, hr, precision, ndcg, pop_hr, pop_precision, pop_ndcg, lift)
            )

        self.stdout.write("")
        self.stdout.write(
            "注：留一法每个用户只有 1 个测试项，Recall@K 与 HR@K 数值相同，"
            "Precision@K 按命中数/K 折算。"
        )