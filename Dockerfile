FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
# 只装运行依赖；测试依赖在本机用 uv 装
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "pydantic-settings>=2.4" "psycopg[binary]>=3.2"
COPY app ./app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
