import os
import re

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

from movies import recommender

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")
RATING_BATCH = 1000
MOVIE_BATCH = 2000


class Command(BaseCommand):
    help = "导入 MovieLens ml-1m 数据集（movies.dat / users.dat / ratings.dat）"

    def add_arguments(self, parser):
        parser.add_argument("--data-dir", default="data/ml-1m", help="数据集目录，默认 data/ml-1m")
        parser.add_argument("--ratings-limit", type=int, default=0, help="仅导入前 N 条评分，0 表示全部")
        parser.add_argument("--reset", action="store_true", help="导入前清空已有数据")

    def handle(self, *args, **options):
        data_dir = options["data_dir"]
        if not os.path.isabs(data_dir):
            data_dir = os.path.join(settings.BASE_DIR, data_dir)
        if not os.path.isdir(data_dir):
            raise CommandError("数据集目录不存在：%s" % data_dir)

        movies_path = os.path.join(data_dir, "movies.dat")
        users_path = os.path.join(data_dir, "users.dat")
        ratings_path = os.path.join(data_dir, "ratings.dat")
        for path in (movies_path, users_path, ratings_path):
            if not os.path.exists(path):
                raise CommandError("缺少数据文件：%s" % path)

        if options["reset"]:
            self.reset_tables()

        with transaction.atomic():
            self.load_movies(movies_path)
            self.load_users(users_path)
            self.load_ratings(ratings_path, options["ratings_limit"])

        self.refresh_movie_stats()
        recommender.invalidate()
        self.stdout.write(self.style.SUCCESS("数据集导入完成"))

    def reset_tables(self):
        with connection.cursor() as cursor:
            # 先删评价：movies_review 对 movies_movie 有外键，裸 SQL 不会走
            # ORM 的级联，留着它会让下面的 DELETE FROM movies_movie 报外键冲突。
            cursor.execute("DELETE FROM movies_review")
            cursor.execute("DELETE FROM movies_rating")
            cursor.execute("DELETE FROM movies_movie_genres")
            cursor.execute("DELETE FROM movies_movie")
            cursor.execute("DELETE FROM movies_genre")
            cursor.execute("DELETE FROM movies_user")
        self.stdout.write("已清空原有数据")

    def load_movies(self, path):
        genres = set()
        rows = []
        with open(path, encoding="latin-1") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("::")
                if len(parts) != 3:
                    continue
                movie_id, title, genre_text = parts
                match = YEAR_PATTERN.search(title)
                year = int(match.group(1)) if match else None
                rows.append((int(movie_id), title.strip(), year))
                for genre in genre_text.split("|"):
                    if genre:
                        genres.add(genre)

        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO movies_genre (name) VALUES (%s)", [(g,) for g in sorted(genres)]
            )
            cursor.execute("SELECT id, name FROM movies_genre")
            genre_map = {name: gid for gid, name in cursor.fetchall()}

            cursor.executemany(
                "INSERT INTO movies_movie (movie_id, title, year, rating_count, rating_avg) "
                "VALUES (%s, %s, %s, 0, 0)",
                rows,
            )

            links = []
            with open(path, encoding="latin-1") as fh:
                for line in fh:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("::")
                    if len(parts) != 3:
                        continue
                    movie_id, _, genre_text = parts
                    for genre in genre_text.split("|"):
                        if genre in genre_map:
                            links.append((int(movie_id), genre_map[genre]))

            for start in range(0, len(links), MOVIE_BATCH):
                cursor.executemany(
                    "INSERT INTO movies_movie_genres (movie_id, genre_id) VALUES (%s, %s)",
                    links[start : start + MOVIE_BATCH],
                )

        self.stdout.write("电影 %d 部，类别 %d 个" % (len(rows), len(genres)))

    def load_users(self, path):
        rows = []
        with open(path, encoding="latin-1") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("::")
                if len(parts) != 5:
                    continue
                user_id, gender, age, occupation, zip_code = parts
                rows.append((int(user_id), gender, int(age), int(occupation), zip_code))

        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO movies_user (user_id, gender, age, occupation, zip_code) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
        self.stdout.write("用户 %d 个" % len(rows))

    def load_ratings(self, path, limit):
        inserted = 0
        batch = []
        with connection.cursor() as cursor:
            with open(path, encoding="latin-1") as fh:
                for line in fh:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    parts = line.split("::")
                    if len(parts) != 4:
                        continue
                    batch.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
                    if len(batch) >= RATING_BATCH:
                        inserted += self.flush_ratings(cursor, batch)
                        batch = []
                        if limit and inserted >= limit:
                            break
                        if inserted % (RATING_BATCH * 100) == 0:
                            self.stdout.write("已导入 %d 条评分" % inserted)
            if batch and not (limit and inserted >= limit):
                inserted += self.flush_ratings(cursor, batch)
        self.stdout.write("评分共 %d 条" % inserted)

    def flush_ratings(self, cursor, batch):
        placeholders = ",".join(["(%s, %s, %s, %s)"] * len(batch))
        params = [value for row in batch for value in row]
        cursor.execute(
            "INSERT INTO movies_rating (user_id, movie_id, rating, timestamp) VALUES " + placeholders,
            params,
        )
        return len(batch)

    def refresh_movie_stats(self):
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE movies_movie m "
                "JOIN (SELECT movie_id, COUNT(*) AS c, AVG(rating) AS a "
                "      FROM movies_rating GROUP BY movie_id) t "
                "ON m.movie_id = t.movie_id "
                "SET m.rating_count = t.c, m.rating_avg = t.a"
            )
        self.stdout.write("已刷新电影评分统计")