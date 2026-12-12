from django.db import migrations, models
from django.db.models import F


def backfill_updated_at(apps, schema_editor):
    """把存量评价的更新时间对齐到首次提交时间。

    直接加一个 auto_now 字段会让已有 17 条评价的 updated_at 变成"迁移执行
    时刻"，比真实时间晚了好几天。这里先加可空字段、用 created_at 回填，再
    改成 auto_now，存量数据才不会说谎。
    """
    Review = apps.get_model("movies", "Review")
    Review.objects.update(updated_at=F("created_at"))


class Migration(migrations.Migration):

    dependencies = [
        ("movies", "0004_review"),
    ]

    operations = [
        migrations.AddField(
            model_name="review",
            name="updated_at",
            field=models.DateTimeField(null=True, db_index=True, verbose_name="更新时间"),
        ),
        migrations.RunPython(backfill_updated_at, migrations.RunPython.noop),
        migrations.AlterField(
            model_name="review",
            name="updated_at",
            field=models.DateTimeField(auto_now=True, db_index=True, verbose_name="更新时间"),
        ),
    ]