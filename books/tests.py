from django.test import TestCase
from django.urls import reverse

from books.models import Author


class AuthorModelTest(TestCase):
    def test_str_representation(self):
        author = Author.objects.create(name="张三", email="zhangsan@163.com")
        self.assertEqual(str(author), "作者：张三")


class AuthorListTests(TestCase):
    """作者列表的统计区、搜索、域名筛选与空状态。

    这些全是模板渲染出来的东西，只能靠断言页面内容与上下文兜住；统计口径
    是否基于全表尤其容易回归，所以单独有用例。
    """

    def setUp(self):
        Author.objects.create(name="张三", email="zhangsan@163.com")
        Author.objects.create(name="李四", email="lisi@qq.com")
        Author.objects.create(name="王五", email="wangwu@163.com")

    def list_url(self):
        return reverse("authors")

    def test_stats_are_counted_over_the_whole_table(self):
        response = self.client.get(self.list_url())
        self.assertEqual(response.context["author_total"], 3)
        self.assertEqual(response.context["domain_total"], 2)
        self.assertEqual(response.context["top_domain"], ("163.com", 2))

    def test_search_matches_name_and_email(self):
        response = self.client.get(self.list_url(), {"q": "163"})
        self.assertEqual([a.name for a in response.context["authors"]], ["张三", "王五"])

        response = self.client.get(self.list_url(), {"q": "李四"})
        self.assertEqual([a.name for a in response.context["authors"]], ["李四"])

    def test_domain_filter_matches_the_part_after_at(self):
        Author.objects.create(name="赵六", email="zhaoliu@sub.163.com")
        response = self.client.get(self.list_url(), {"domain": "163.com"})
        self.assertEqual([a.name for a in response.context["authors"]], ["张三", "王五"])

    def test_stats_do_not_shrink_after_filtering(self):
        response = self.client.get(self.list_url(), {"domain": "qq.com"})
        self.assertEqual(response.context["total"], 1)
        self.assertEqual(response.context["author_total"], 3)

    def test_empty_result_names_the_keyword(self):
        response = self.client.get(self.list_url(), {"q": "查无此人"})
        self.assertContains(response, "没有找到与「查无此人」匹配的作者")
        self.assertContains(response, "清除筛选")
        self.assertNotContains(response, "zhangsan@163.com")

    def test_empty_table_gets_its_own_hint(self):
        Author.objects.all().delete()
        response = self.client.get(self.list_url())
        self.assertContains(response, "还没有作者数据")
        self.assertContains(response, "/admin/books/author/add/")