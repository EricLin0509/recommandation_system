from django.urls import path

from movies import views

app_name = "movies"

urlpatterns = [
    path("", views.movie_list, name="list"),
    # 放在 <int:movie_id>/ 之前只是为了让"me"这类静态段先匹配，
    # 实际上 int 转换器不会接受 "me"，顺序不影响正确性。
    path("me/", views.my_recommendations, name="my_recommendations"),
    path("me/profile/", views.user_profile, name="user_profile"),
    path("<int:movie_id>/", views.movie_detail, name="detail"),
    path("<int:movie_id>/rate/", views.rate_movie, name="rate"),
]