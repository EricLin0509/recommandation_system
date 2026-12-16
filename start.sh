#!/usr/bin/env bash
# 一键启动：编译 C++ 扩展 -> 迁移数据库 -> 导入数据集（首次）-> 起开发服务器
#
#   ./start.sh                  默认 127.0.0.1:8000
#   ./start.sh --port 8080      换端口
#   ./start.sh --host 0.0.0.0   对外开放
#   ./start.sh --import         强制重新导入 ml-1m
#   ./start.sh --reset          清空后重新导入
#   ./start.sh --no-build       跳过扩展编译
#   ./start.sh --no-import      表为空时也不自动导入

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DO_BUILD=1
DO_IMPORT=0
DO_RESET=0
AUTO_IMPORT=1

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --import)
            DO_IMPORT=1
            shift
            ;;
        --reset)
            DO_IMPORT=1
            DO_RESET=1
            shift
            ;;
        --no-build)
            DO_BUILD=0
            shift
            ;;
        --no-import)
            AUTO_IMPORT=0
            shift
            ;;
        *)
            echo "未知参数：$1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# 优先使用项目内虚拟环境，否则回退到系统 python3
if [[ -x .venv/bin/python ]]; then
    PY=".venv/bin/python"
elif [[ -x venv/bin/python ]]; then
    PY="venv/bin/python"
else
    PY="$(command -v python3)"
fi

echo "==> Python: $("$PY" -c 'import sys; print(sys.executable)')"

# ---------- 1. 编译 fastcf 扩展 ----------
# 只在 .so 缺失，或 main.cpp / setup.py 比 .so 新时才重新编译
if [[ $DO_BUILD -eq 1 ]]; then
    SO_PATH="$(ls movies/fastcf/fastcf*.so 2>/dev/null | head -n 1 || true)"

    if [[ -z "$SO_PATH" ]]; then
        NEED_BUILD=1
    elif [[ movies/fastcf/main.cpp -nt "$SO_PATH" ]] || [[ movies/fastcf/setup.py -nt "$SO_PATH" ]]; then
        NEED_BUILD=1
    else
        NEED_BUILD=0
    fi

    if [[ $NEED_BUILD -eq 1 ]]; then
        echo "==> 编译 fastcf 扩展（-O3 -Wall -Werror）"
        (cd movies/fastcf && "$PY" setup.py build_ext --inplace)
    else
        echo "==> fastcf 扩展已是最新，跳过编译"
    fi
fi

# ---------- 2. 数据库迁移 ----------
echo "==> 检查数据库连接并执行迁移"
if ! "$PY" manage.py migrate --noinput; then
    echo "" >&2
    echo "数据库迁移失败。请确认：" >&2
    echo "  1. MariaDB / MySQL 已启动" >&2
    echo "  2. 库已创建：CREATE DATABASE test_recommendation_system CHARACTER SET utf8mb4;" >&2
    echo "  3. 账号可登录：django@localhost，必要时用 DB_USER / DB_PASSWORD / DB_NAME 环境变量覆盖" >&2
    exit 1
fi

# ---------- 3. 数据集导入 ----------
# 统计已有评分条数；查询失败（例如表还没建好）按 0 处理
RATING_COUNT="$(
    "$PY" manage.py shell -c "
from movies.models import Rating
print('RATINGS=%d' % Rating.objects.count())
" 2>/dev/null | grep -o 'RATINGS=[0-9]*' | cut -d= -f2 || true
)"
RATING_COUNT="${RATING_COUNT:-0}"

if [[ $DO_IMPORT -eq 1 ]]; then
    echo "==> 导入 ml-1m 数据集（当前已有 $RATING_COUNT 条评分）"
    IMPORT_ARGS=(import_ml1m)
    [[ $DO_RESET -eq 1 ]] && IMPORT_ARGS+=(--reset)
    "$PY" manage.py "${IMPORT_ARGS[@]}"
elif [[ "$RATING_COUNT" -eq 0 && $AUTO_IMPORT -eq 1 ]]; then
    if [[ -f data/ml-1m/ratings.dat ]]; then
        echo "==> 评分表为空，自动导入 ml-1m（约 100 万条，需要一两分钟）"
        "$PY" manage.py import_ml1m
    else
        echo "!!> 评分表为空，且找不到 data/ml-1m/ratings.dat" >&2
        echo "!!> 请把 ml-1m 放到 data/ml-1m/ 后重新启动，或用 --import 指定" >&2
    fi
else
    echo "==> 已有 $RATING_COUNT 条评分，跳过导入"
fi

# ---------- 4. 启动服务 ----------
echo ""
echo "==> 启动开发服务器 http://$HOST:$PORT/"
echo "==> 模型在服务进程启动时后台预热，首个请求不必等 2 s"
echo ""

# 交给 runserver 进程自己的 ready() 去预热：另起一个进程跑 warmup 命令只会
# 暖到那个随后就退出的进程，对真正的服务进程没有任何帮助。
export MOVIES_PREWARM=1
exec "$PY" manage.py runserver "$HOST:$PORT"