"""Django settings for recommendation_system project."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "django-insecure-8z1m4kq7v2w9x0r5t6y3p4n8c2b1a9s7d5f6g4h0j3k2l1q8w9e",
)

DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"

# ItemCF 模型只读、线程安全，建一次就能全进程复用。首次请求要读 100 万条评分
# 再建相似度矩阵（findings.md 实测约 2 s），开启预热后进程启动即在后台线程里
# 建好，第一个访问者不必等。start.sh 默认开启；测试与其它管理命令不设它。
RECOMMENDER_PREWARM = os.environ.get("MOVIES_PREWARM", "0") == "1"

# 预热跑在后台线程里，没有 handler 就等于什么都没发生——日志会落到 Python
# 的 lastResort 兜底（只输出 WARNING 以上），所以单独给推荐器配一个控制台
# 输出。不接管 Django 自己的日志配置。
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "loggers": {"movies.recommender": {"handlers": ["console"], "level": "INFO"}},
}

ALLOWED_HOSTS = ["127.0.0.1", "localhost"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "books.apps.BooksConfig",
    "movies.apps.MoviesConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "recommendation_system.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "recommendation_system.wsgi.application"
ASGI_APPLICATION = "recommendation_system.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.mysql",
        "NAME": os.environ.get("DB_NAME", "test_recommendation_system"),
        "USER": os.environ.get("DB_USER", "django"),
        "PASSWORD": os.environ.get("DB_PASSWORD", ""),
        "HOST": os.environ.get("DB_HOST", "127.0.0.1"),
        "PORT": os.environ.get("DB_PORT", "3306"),
        "OPTIONS": {
            "charset": "utf8mb4",
            "init_command": "SET sql_mode='STRICT_TRANS_TABLES'",
        },
    }
}

# books / movies 不维护迁移文件，表结构以现有数据库为准。
# 置为 None 让 Django 把它们当作"无迁移应用"，模型状态直接取当前 models.py，
# 于是 migrate 不会再报"模型有变更尚未写入迁移"。
MIGRATION_MODULES = {
    "books": None,
    "movies": None,
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "zh-hans"
TIME_ZONE = "Asia/Shanghai"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"