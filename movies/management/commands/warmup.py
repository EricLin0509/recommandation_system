"""预热 ItemCF 模型：把读库与建矩阵的开销从首个请求挪到进程启动时。

用法:
    python3 manage.py warmup

只读不写，评分表为空时直接返回，不会把空模型当成预热成功。部署脚本可以在
起 gunicorn / uwsgi 之前跑一次；开发用的 start.sh 走的是另一条路——置
MOVIES_PREWARM=1 让服务进程自己在 ready() 里预热（runserver 会自动重载，
预先跑一次命令只会暖到一个随后就退出的进程）。
"""

from django.core.management.base import BaseCommand

from movies import recommender
from movies.models import Rating


class Command(BaseCommand):
    help = "预热 ItemCF 相似度矩阵，避免首个请求阻塞在读库与建模上"

    def handle(self, *args, **options):
        total = Rating.objects.count()
        if total == 0:
            self.stdout.write("评分表为空，跳过预热（先执行 import_ml1m）")
            return

        # 先清掉可能存在的旧模型，报出来的耗时才只包含这一次构建
        recommender.invalidate()
        elapsed, n_items = recommender.warmup()
        self.stdout.write(
            "预热完成：%d 条评分 → %d x %d 相似度矩阵，耗时 %.0f ms"
            % (total, n_items, n_items, elapsed * 1000)
        )