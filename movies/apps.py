import os
import sys

from django.apps import AppConfig
from django.conf import settings


class MoviesConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "movies"
    verbose_name = "电影推荐"

    def ready(self):
        """启动时在后台线程里预热 ItemCF 模型，把等待从首个请求挪到进程启动。

        只在 RECOMMENDER_PREWARM 打开时执行（start.sh 会置 MOVIES_PREWARM=1），
        所以 migrate / test / shell 这些一次性命令不会被读 100 万条评分拖慢，
        测试库也不会多出一条后台线程。

        runserver 的自动重载父进程只负责监视文件、不处理请求，预热交给子进程
        就够了，否则同一份模型会在两个进程里各建一遍。
        """
        if not getattr(settings, "RECOMMENDER_PREWARM", False):
            return
        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") is None:
            return

        from movies import recommender

        recommender.warmup_async()