from django import forms


class ReviewForm(forms.Form):
    """站点评价表单：1~5 星 + 可选短评。

    星级用 TypedChoiceField 而不是 NumberInput，原因有两个：
    一是 1~5 的边界由 choices 兜住，越界值在表单层就被拒掉，不用在视图里再判一次；
    二是 RadioSelect 让模板可以画成五个并排的星，点一下就能选。
    """

    rating = forms.TypedChoiceField(
        label="我的评分",
        choices=[(star, "%d 星" % star) for star in range(5, 0, -1)],
        coerce=int,
        initial=5,
        widget=forms.RadioSelect(attrs={"class": "star-radio"}),
        error_messages={
            "required": "请选择一个星级",
            "invalid_choice": "星级只能是 1~5",
        },
    )
    comment = forms.CharField(
        label="短评",
        required=False,
        max_length=200,
        widget=forms.Textarea(
            attrs={"rows": 3, "placeholder": "说说你的看法（选填，200 字以内）"}
        ),
        error_messages={"max_length": "短评最多 200 字"},
    )