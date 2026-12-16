from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render

from books.forms import AuthorForm
from books.models import Author

# 作者表的邮箱域名药丸最多铺 8 个，再多一行就塞不下了
AUTHOR_PILL_LIMIT = 8


def base_html(request):
    return render(request, "base.html")


def _email_domain(email):
    """@ 之后的部分，小写；没有 @ 时返回空串。

    不用 `email__endswith="@" + domain` 走数据库，是因为那样 "a@sub.163.com"
    也会被 "163.com" 命中；Author 表只有几十行，取回来在 Python 里切开更准。
    """
    at = email.rfind("@")
    return email[at + 1 :].lower() if at >= 0 else ""


def authors(request):
    """作者列表：统计区 + 搜索 + 邮箱域名筛选 + 空状态。

    Author 只有姓名和邮箱两个字段，能讲的统计就是"多少位作者、邮箱散落在
    几个域名"；域名顺带充当筛选维度，和电影列表的类别药丸是同一套交互。
    统计口径始终基于全表，所以筛选之后统计条不会跟着变小，用户能看出自己
    从多少位里筛出了多少位。
    """
    raw_keyword = request.GET.get("q", "").strip()
    keyword = raw_keyword.lower()
    domain = request.GET.get("domain", "").strip().lower()

    all_authors = list(Author.objects.order_by("id"))

    domain_counts = {}
    for author in all_authors:
        key = _email_domain(author.email)
        domain_counts[key] = domain_counts.get(key, 0) + 1

    rows = all_authors
    if keyword:
        rows = [
            author
            for author in rows
            if keyword in author.name.lower() or keyword in author.email.lower()
        ]
    if domain:
        rows = [author for author in rows if _email_domain(author.email) == domain]

    top_domains = sorted(domain_counts.items(), key=lambda item: (-item[1], item[0]))

    context = {
        "authors": rows,
        "total": len(rows),
        "author_total": len(all_authors),
        "domain_total": len(domain_counts),
        "top_domain": top_domains[0] if top_domains else None,
        "domains": [
            {"name": name, "count": count}
            for name, count in top_domains[:AUTHOR_PILL_LIMIT]
            if name
        ],
        "keyword": raw_keyword,
        "domain": domain,
    }
    return render(request, "author.html", context)


def author_detail(request, pk):
    author = get_object_or_404(Author, pk=pk)
    return render(request, "author_detail.html", {"author": author})


def author_edit(request, pk):
    """修改作者：GET 渲染表单，POST 校验通过后保存并回到详情页。

    校验失败时不跳转，把带错误的 form 原样渲染回去，用户输入不会丢。
    """
    author = get_object_or_404(Author, pk=pk)
    form = AuthorForm(request.POST or None, instance=author)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "已保存作者「%s」的修改" % author.name)
        return redirect("author_detail", pk=author.pk)
    return render(request, "author_form.html", {"author": author, "form": form})


def author_delete(request, pk):
    """删除作者：GET 只渲染确认页，POST 才真正删除。

    删除不可逆，所以不做 GET 即删——浏览器预取或爬虫扫一遍链接就会把数据
    删掉。先把名字取出来再删，否则删除后 author.name 读不到，提示信息会空。
    """
    author = get_object_or_404(Author, pk=pk)
    if request.method == "POST":
        name = author.name
        author.delete()
        messages.success(request, "已删除作者「%s」" % name)
        return redirect("authors")
    return render(request, "author_confirm_delete.html", {"author": author})