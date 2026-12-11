from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render

from books.forms import AuthorForm
from books.models import Author


def base_html(request):
    return render(request, "base.html")


def authors(request):
    all_authors = Author.objects.all()
    return render(request, "author.html", {"all_authors": all_authors})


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