from django.contrib import admin
from django.urls import path
from django.views.generic import RedirectView

import books.views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", RedirectView.as_view(pattern_name="authors", permanent=False), name="home"),
    path("base/", books.views.base_html, name="base"),
    path("authors/", books.views.authors, name="authors"),
]