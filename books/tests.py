from django.test import TestCase

from books.models import Author


class AuthorModelTest(TestCase):
    def test_str_representation(self):
        author = Author.objects.create(name="张三", email="zhangsan@163.com")
        self.assertEqual(str(author), "作者：张三")