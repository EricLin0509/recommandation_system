from django.db import models

AGE_CHOICES = [
    (1, "Under 18"),
    (18, "18-24"),
    (25, "25-34"),
    (35, "35-44"),
    (45, "45-49"),
    (50, "50-55"),
    (56, "56+"),
]

OCCUPATION_CHOICES = [
    (0, "other"),
    (1, "academic/educator"),
    (2, "artist"),
    (3, "clerical/admin"),
    (4, "college/grad student"),
    (5, "customer service"),
    (6, "doctor/health care"),
    (7, "executive/managerial"),
    (8, "farmer"),
    (9, "homemaker"),
    (10, "K-12 student"),
    (11, "lawyer"),
    (12, "programmer"),
    (13, "retired"),
    (14, "sales/marketing"),
    (15, "scientist"),
    (16, "self-employed"),
    (17, "technician/engineer"),
    (18, "tradesman/craftsman"),
    (19, "unemployed"),
    (20, "writer"),
]

GENDER_CHOICES = [
    ("M", "男"),
    ("F", "女"),
]


class Genre(models.Model):
    name = models.CharField(max_length=32, unique=True, verbose_name="类别")

    class Meta:
        db_table = "movies_genre"
        verbose_name = "电影类别"
        verbose_name_plural = verbose_name

    def __str__(self):
        return self.name


class Movie(models.Model):
    movie_id = models.IntegerField(primary_key=True, verbose_name="电影ID")
    title = models.CharField(max_length=255, db_index=True, verbose_name="片名")
    year = models.SmallIntegerField(null=True, blank=True, db_index=True, verbose_name="年份")
    genres = models.ManyToManyField(
        Genre, related_name="movies", db_table="movies_movie_genres", verbose_name="类别"
    )
    rating_count = models.IntegerField(default=0, db_index=True, verbose_name="评分人数")
    rating_avg = models.FloatField(default=0.0, db_index=True, verbose_name="平均评分")

    class Meta:
        db_table = "movies_movie"
        ordering = ["-rating_count", "movie_id"]
        verbose_name = "电影"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "%s (%s)" % (self.title, self.year or "未知")

    @property
    def genre_text(self):
        return " / ".join(g.name for g in self.genres.all())

    @property
    def poster_initial(self):
        """片名首字母，用于生成占位海报。

        数据集里没有封面图，前端用渐变方块 + 首字母代替真实海报，布局仍与
        设计稿一致。跳过开头的 "The " 让首字母更有辨识度。
        """
        title = self.title.lstrip("\"'([ ").strip()
        if title.upper().startswith("THE "):
            title = title[4:]
        for char in title:
            if char.isalnum():
                return char.upper()
        return "?"

    @property
    def poster_tone(self):
        """占位海报的配色编号 0~7，按 movie_id 取模，保证同一部片颜色稳定。"""
        return self.movie_id % 8


class MlUser(models.Model):
    user_id = models.IntegerField(primary_key=True, verbose_name="用户ID")
    gender = models.CharField(max_length=1, choices=GENDER_CHOICES, verbose_name="性别")
    age = models.SmallIntegerField(choices=AGE_CHOICES, verbose_name="年龄段")
    occupation = models.SmallIntegerField(choices=OCCUPATION_CHOICES, verbose_name="职业")
    zip_code = models.CharField(max_length=10, blank=True, verbose_name="邮编")

    class Meta:
        db_table = "movies_user"
        verbose_name = "数据集用户"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "用户 %s" % self.user_id


class Rating(models.Model):
    user_id = models.IntegerField(db_index=True, verbose_name="用户ID")
    movie = models.ForeignKey(
        Movie, on_delete=models.CASCADE, related_name="ratings", db_column="movie_id", verbose_name="电影"
    )
    rating = models.PositiveSmallIntegerField(verbose_name="评分")
    timestamp = models.BigIntegerField(verbose_name="评分时间戳")

    class Meta:
        db_table = "movies_rating"
        unique_together = ("user_id", "movie")
        indexes = [
            models.Index(fields=["-timestamp"], name="idx_rating_time"),
            models.Index(fields=["user_id", "timestamp"], name="idx_rating_user_time"),
            models.Index(fields=["movie_id", "rating"], name="idx_rating_movie_score"),
        ]
        verbose_name = "评分记录"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "用户 %s -> 电影 %s : %s 分" % (self.user_id, self.movie_id, self.rating)


class Review(models.Model):
    """站点用户主动提交的评价，与导入的 Rating 表分开存放。

    分开的意义：`movies_rating` 是 ml-1m 数据集，重新导入（--reset）会整体清空，
    不能让用户输入混进去。建模时两者合并，同 (user, movie) 以 Review 覆盖 Rating，
    于是"我改了评分、推荐立刻变"的语义成立，数据集本身仍然只读。
    """

    user_id = models.IntegerField(db_index=True, verbose_name="用户ID")
    movie = models.ForeignKey(
        Movie, on_delete=models.CASCADE, related_name="reviews", db_column="movie_id", verbose_name="电影"
    )
    rating = models.PositiveSmallIntegerField(verbose_name="评分")
    comment = models.CharField(max_length=200, blank=True, verbose_name="短评")
    created_at = models.DateTimeField(auto_now_add=True, db_index=True, verbose_name="提交时间")
    # auto_now 每次 save 都会刷新，所以 update_or_create 覆盖已有评价时这个
    # 时间会跟着变；created_at 是 auto_now_add，永远停在首次提交那一刻。
    # 页面显示的是 updated_at，否则"更新评价"后时间列纹丝不动，看起来像没生效。
    updated_at = models.DateTimeField(auto_now=True, db_index=True, verbose_name="更新时间")

    class Meta:
        db_table = "movies_review"
        unique_together = ("user_id", "movie")
        verbose_name = "用户评价"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "用户 %s -> 电影 %s : %s 星" % (self.user_id, self.movie_id, self.rating)