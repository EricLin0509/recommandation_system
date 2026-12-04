from decimal import Decimal

from django.db import models


class Book(models.Model):
    title = models.CharField(max_length=30, unique=True, verbose_name="书名")
    publisher = models.CharField(max_length=50, verbose_name="出版社")
    price = models.DecimalField(max_digits=7, decimal_places=2, verbose_name="定价")
    retail_price = models.DecimalField(
        max_digits=7, decimal_places=2, verbose_name="零售价", default=Decimal("30.00")
    )

    class Meta:
        db_table = "books_book"
        verbose_name = "图书"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "title:%s pub:%s price:%s" % (self.title, self.publisher, self.price)


class Author(models.Model):
    name = models.CharField(max_length=30, verbose_name="姓名")
    email = models.EmailField(verbose_name="邮箱")

    class Meta:
        db_table = "books_author"
        verbose_name = "作者"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "作者：%s" % self.name


class UserInfo(models.Model):
    username = models.CharField(max_length=24, verbose_name="用户注册")
    password = models.CharField(max_length=24, verbose_name="密码")

    class Meta:
        db_table = "books_userinfo"
        verbose_name = "用户信息"
        verbose_name_plural = verbose_name

    def __str__(self):
        return "用户：%s" % self.username