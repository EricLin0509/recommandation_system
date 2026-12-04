from django.contrib import admin
from django.urls import include, path

import books.views
import movies.views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", movies.views.home, name="home"),
    path("movies/", include("movies.urls")),
    path("base/", books.views.base_html, name="base"),
    path("authors/", books.views.authors, name="authors"),
]