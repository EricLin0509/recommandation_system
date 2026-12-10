from django.urls import path

from movies import views

app_name = "movies"

urlpatterns = [
    path("", views.movie_list, name="list"),
    path("<int:movie_id>/", views.movie_detail, name="detail"),
    path("<int:movie_id>/rate/", views.rate_movie, name="rate"),
]