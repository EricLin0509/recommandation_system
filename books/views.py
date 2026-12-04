from django.shortcuts import render

from books.models import Author


def base_html(request):
    return render(request, "base.html")


def authors(request):
    all_authors = Author.objects.all()
    return render(request, "author.html", {"all_authors": all_authors})