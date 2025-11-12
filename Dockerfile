FROM nvidia/cuda:13.0.2-cudnn-devel-ubuntu22.04

RUN apt update -o Acquire::AllowInsecureRepositories=true && \
    apt install -y --no-install-recommends git && \
    apt install -y --allow-unauthenticated python3 python3-pip python-is-python3  && \
    pip install uv


# 设置工作目录
WORKDIR /workspace

# uv sync    && \
# uv pip install ipykernel  && \
# uv pip install -e .

# docker build --build-arg HTTPS_PROXY=http://192.168.200.24:7890 --build-arg HTTP_PROXY=http://192.168.200.24:7890 -t cc/cuda:13.0.2-cudnn-devel-ubuntu22.04 .
