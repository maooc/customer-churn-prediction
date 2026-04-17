# 使用 Python 3.10 slim 作为基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 配置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=models \
    FLASK_APP=app.py \
    FLASK_RUN_HOST=0.0.0.0 \
    FLASK_RUN_PORT=5000

# 安装系统依赖（如果需要编译某些 Python 包）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 先复制 requirements.txt 以利用 Docker 缓存层
COPY requirements.txt .

# 安装 Python 依赖（包括 gunicorn 用于生产环境）
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# 复制项目代码
COPY . .

# 在构建时生成数据和训练模型
# 注意：这会在镜像构建阶段执行，确保模型文件包含在镜像中
RUN python generate_data.py && python train.py

# 清理构建依赖以减小镜像体积
RUN apt-get purge -y --auto-remove gcc \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# 暴露 5000 端口
EXPOSE 5000

# 使用 gunicorn 启动服务（推荐用于生产环境）
# workers 数量可根据 CPU 核心数调整，这里设置为 4
# 如需调试可使用：CMD ["python", "app.py"]
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "4", "--timeout", "120", "app:app"]
