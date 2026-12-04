from django.contrib import admin

from books.models import Author, Book, UserInfo


@admin.register(Book)
class BookAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "publisher", "price", "retail_price")
    search_fields = ("title", "publisher")
    list_filter = ("publisher",)


@admin.register(Author)
class AuthorAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "email")
    search_fields = ("name", "email")


@admin.register(UserInfo)
class UserInfoAdmin(admin.ModelAdmin):
    list_display = ("id", "username")
    search_fields = ("username",)