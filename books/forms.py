from django import forms

from books.models import Author


class AuthorForm(forms.ModelForm):
    """作者编辑表单：只暴露 name / email 两个字段。

    用 ModelForm 而不是手写 Form，是因为必填、最大长度、邮箱格式这些规则
    已经写在模型字段上，重复一遍只会让两处逐渐走样。
    """

    class Meta:
        model = Author
        fields = ["name", "email"]
        widgets = {
            "name": forms.TextInput(
                attrs={"class": "form-input", "placeholder": "作者姓名"}
            ),
            "email": forms.EmailInput(
                attrs={"class": "form-input", "placeholder": "name@example.com"}
            ),
        }
        error_messages = {
            "name": {
                "required": "请填写作者姓名",
                "max_length": "姓名最多 30 个字符",
            },
            "email": {
                "required": "请填写邮箱",
                "invalid": "邮箱格式不正确",
            },
        }