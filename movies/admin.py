from django.contrib import admin

from movies.models import Genre, MlUser, Movie, Rating, Review


@admin.register(Genre)
class GenreAdmin(admin.ModelAdmin):
    list_display = ("id", "name")
    search_fields = ("name",)


@admin.register(Movie)
class MovieAdmin(admin.ModelAdmin):
    list_display = ("movie_id", "title", "year", "rating_count", "rating_avg")
    search_fields = ("title",)
    list_filter = ("year", "genres")
    filter_horizontal = ("genres",)


@admin.register(MlUser)
class MlUserAdmin(admin.ModelAdmin):
    list_display = ("user_id", "gender", "age", "occupation", "zip_code")
    list_filter = ("gender", "age", "occupation")
    search_fields = ("user_id",)


@admin.register(Rating)
class RatingAdmin(admin.ModelAdmin):
    list_display = ("id", "user_id", "movie", "rating", "timestamp")
    list_filter = ("rating",)
    search_fields = ("user_id", "movie__title")
    raw_id_fields = ("movie",)


@admin.register(Review)
class ReviewAdmin(admin.ModelAdmin):
    list_display = ("id", "user_id", "movie", "rating", "created_at", "updated_at")
    list_filter = ("rating", "created_at")
    search_fields = ("user_id", "movie__title", "comment")
    raw_id_fields = ("movie",)
    ordering = ("-created_at",)