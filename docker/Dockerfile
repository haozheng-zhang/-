# 使用Python 3.10官方镜像作为基础镜像
FROM python:3.10-slim

# 设置工作目录（后期通过-v挂载项目到这里）
WORKDIR /app

# 配置pip使用阿里云镜像源
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ && \
    pip config set global.trusted-host mirrors.aliyun.com

COPY requirements.txt /app/requirements.txt
RUN pip install --disable-pip-version-check --progress-bar off --upgrade pip && \
    pip install --disable-pip-version-check --progress-bar off -r requirements.txt

# 暴露服务端口
# 8000: rag_api.py的RAG检索服务
# 8088: middle.py的中间层适配服务
EXPOSE 8000 8088

# 使用启动脚本同时运行两个服务
# 通过-v挂载项目目录到/app即可
CMD ["/app/start.sh"]
