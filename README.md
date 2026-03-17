# RAG-API 通义灵眸数字人适配系统

## 📋 项目概述

这是一个为**通义灵眸数字人**提供本地知识库检索能力的后端系统。通过RAG（检索增强生成）技术，将本地数据库与大模型相结合，突破通义灵眸原生的模型连接限制。

### 问题背景

通义灵眸的数字人连接自研模型存在严重限制——无法连接带有自己数据库的本地模型，只能连接已有的公共大模型。本项目通过中间层架构解决这一问题。

---

## 🏗️ 系统架构

```
┌─────────────────────┐
│   通义灵眸数字人      │
│   (Tongyie Lingxiu)  │
└──────────────┬──────┘
               │
         HTTP/HTTP2
         (Nginx转发)
               │
        ┌──────▼──────────┐
        │   中间层服务     │
        │  (middle.py)    │
        │   :8088         │
        └────┬────────┬───┘
             │        │
       ┌─────▼──┐   ┌─▼──────────┐
       │ RAG API │   │  大模型API  │
       │:8000   │   │(DeepSeek等) │
       └─────┬──┘   └─────────────┘
             │
       ┌─────▼──────────┐
       │  本地知识库    │
       │(嵌入向量+文本)  │
       └────────────────┘
```

**核心流程：**
1. 通义灵眸发送用户查询到中间层
2. 中间层将查询转发给RAG服务进行知识库检索
3. RAG服务基于文本嵌入和语义相似度返回相关文档
4. 中间层将检索结果作为上下文与用户查询一起发送给大模型
5. 大模型基于增强上下文生成回复，通过中间层返回给通义灵眸

---

## ✨ 主要特性

- **RAG检索增强**：使用BERT进行语义理解，精准检索知识库
- **流式响应**：支持流式输出，提升用户体验
- **OpenAI兼容**：中间层完全兼容OpenAI API格式
- **多模型支持**：可配置不同的大模型类型（DeepSeek、GPT等）
- **容器化部署**：提供Docker镜像，一键部署到云服务器
- **Nginx反向代理**：解决HTTP2兼容性问题

---

## 📦 项目文件结构

```
.
├── middle.py              # 中间层服务 - 连接RAG和大模型
├── rag_api.py            # RAG检索API服务
├── start.sh              # 同时启动两个服务的脚本
├── README.md             # 项目文档
├── docker/
│   ├── Dockerfile        # Docker镜像配置
│   └── requirements.txt   # Python依赖
```

---

## 🔧 系统要求

| 组件 | 要求 |
|------|------|
| **Python** | 3.10+ |
| **内存** | 8GB+ (推荐16GB+) |
| **显卡** | 可选，CUDA显卡可加速向量计算 |
| **存储** | 取决于知识库大小 |
| **OS** | Linux (推荐) 或 Windows |

### 依赖包

- **FastAPI** - 异步Web框架
- **Transformers** - 预训练模型（BERT用于文本嵌入）
- **PyTorch** - 深度学习框架
- **scikit-learn** - 余弦相似度计算
- **Uvicorn** - ASGI服务器
- **Requests** - HTTP客户端

完整列表见 `docker/requirements.txt`

---

## 🚀 部署指南

### 方案一：Docker部署（推荐）

#### 1. 构建Docker镜像

```bash
cd docker
docker build . -t rag-api:latest
```

#### 2. 启动容器

```bash
# 将 $PATH 替换为你的项目目录，例如 /root/jiekou
docker run -d \
  --name rag-api \
  -p 28088:8088 \
  -p 28000:8000 \
  -v $PATH:/app \
  --security-opt seccomp=unconfined \
  rag-api:latest
```

**参数说明：**
- `-d` - 后台运行
- `--name rag-api` - 容器名称
- `-p 28088:8088` - 中间层服务端口映射
- `-p 28000:8000` - RAG服务端口映射
- `-v $PATH:/app` - 挂载项目目录到容器内 `/app`
- `--security-opt seccomp=unconfined` - 解除安全限制（允许torch运行）

#### 3. 查看日志

```bash
docker logs -f rag-api
```

### 方案二：本地部署

#### 1. 安装依赖

```bash
pip install -r docker/requirements.txt
```

#### 2. 修改配置

编辑 `rag_api.py` 和 `middle.py` 文件，替换：
- `您的路径` - 知识库文件路径
- `您的大模型API密钥` - 实际的API Key
- `您的大模型API地址` - 大模型的API端点

#### 3. 启动服务

```bash
chmod +x start.sh
./start.sh
```

---

## ⚙️ 配置说明

### RAG服务 (rag_api.py)

需要准备以下文件：

```python
# 修改以下配置项
"您的文本片段文件.json"      # 包含分割好的知识库文本
"您的嵌入向量文件.npy"       # BERT预计算的向量文件
```

**文件格式：**

**文本片段JSON** (`chunks.json`)
```json
["文本片段1", "文本片段2", "文本片段3", ...]
```

**嵌入向量** (`embeddings.npy`)
```python
# NumPy格式，shape为 (文本数量, 向量维度)
# 例如 (1000, 768) - 1000个文本，每个768维向量
```

### 中间层服务 (middle.py)

```python
# 必须配置的API信息
RAG_API_URL = "http://127.0.0.1:8000/retrieve"  # RAG服务地址
DEEPSEEK_API_KEY = "你的API密钥"                 # 大模型API密钥
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"  # 大模型地址
```

---

## 🌐 Nginx配置（重要）

**注意：** 通义灵眸强制使用HTTP/2，但Uvicorn不支持HTTP/2升级，必须通过Nginx进行转发。

### 添加Nginx配置

编辑 `/etc/nginx/sites-available/default` 或创建新文件 `/etc/nginx/conf.d/rag-api.conf`：

```nginx
upstream rag_backend {
    server localhost:28088;
}

server {
    listen 18088 default_server;
    server_name _;

    # 优化超时配置
    proxy_connect_timeout 60s;
    proxy_send_timeout 300s;
    proxy_read_timeout 300s;

    location / {
        proxy_pass http://rag_backend;
        proxy_redirect off;
        
        # 头部配置
        proxy_set_header HOST $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # 文件上传配置
        client_max_body_size 30m;
        client_body_buffer_size 128k;
        
        # 缓冲配置
        proxy_buffer_size 4k;
        proxy_buffers 4 32k;
        proxy_busy_buffers_size 64k;
        proxy_temp_file_write_size 64k;
        
        # HTTP版本配置（禁用HTTP/2升级）
        proxy_http_version 1.1;
        proxy_set_header Upgrade "";
        proxy_set_header Connection "";
        proxy_set_header HTTP2-Settings "";
        
        # 流式响应支持
        proxy_buffering off;
        
        # 缓存控制
        add_header Cache-Control "no-cache, no-store, must-revalidate" always;
        add_header X-Proxy-Protocol "HTTP/1.1" always;
    }

    # 错误页面
    error_page 404 /404.html;
    error_page 500 502 503 504 /50x.html;

    # 日志配置
    access_log /var/log/nginx/rag-api.access.log;
    error_log /var/log/nginx/rag-api.error.log;
}
```

### 重载Nginx配置

```bash
sudo nginx -t              # 测试配置是否正确
sudo nginx -s reload       # 重载配置
```

### 验证配置

```bash
# 测试中间层服务是否正常
curl http://localhost:18088/health

# 查看Nginx日志
tail -f /var/log/nginx/rag-api.access.log
```

---

## 📡 API端点

### RAG检索服务 (端口 8000)

**POST** `/retrieve`
```json
{
  "user_query": "你的问题"
}
```

**返回示例：**
```json
{
  "status": "success",
  "data": "相关的知识库内容..."
}
```

### 中间层服务 (端口 8088)

**POST** `/v1/chat/completions`

OpenAI兼容的聊天完成接口，支持流式响应。

---

## 🔍 常见问题

### Q1: 如何准备知识库数据？

需要使用BERT模型将文本转换为向量：

```python
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

# 加载模型
tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
model = AutoModel.from_pretrained("bert-base-chinese")

# 处理文本
text_chunks = ["文本1", "文本2", ...]
embeddings = []

for text in text_chunks:
    with torch.no_grad():
        inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        emb = model(**inputs).last_hidden_state[:, 0, :].numpy()
        embeddings.append(emb[0])

# 保存
np.save("embeddings.npy", np.array(embeddings))
```

### Q2: 如何更换大模型？

编辑 `middle.py` 文件：

```python
# 支持任何OpenAI兼容的API
DEEPSEEK_API_URL = "https://api.your-model.com/v1/chat/completions"
```

### Q3: 如何查看服务日志？

**Docker方式：**
```bash
docker logs -f rag-api
```

**本地运行：**
日志自动打印到控制台

### Q4: 容器无法启动？

检查：
1. 镜像构建是否成功：`docker images`
2. 端口是否被占用：`sudo lsof -i :8088`
3. 项目路径挂载是否正确：`docker inspect rag-api`

### Q5: 通义灵眸连接失败？

1. 检查Nginx是否正常运行：`sudo service nginx status`
2. 测试中间层连通性：`curl http://服务器IP:18088/health`
3. 确保防火墙允许18088端口

---

## 📊 性能优化建议

1. **向量计算加速**
   - 使用GPU：安装CUDA和PyTorch GPU版本
   - 增加batch_size以充分利用硬件

2. **检索性能**
   - 调整 `k` 参数（默认8）以平衡准确性和速度
   - 使用向量数据库（Milvus/Pinecone）替代NumPy存储

3. **API响应**
   - 启用gzip压缩
   - 增加worker数量：`uvicorn app:app --workers 4`

---

## 📝 许可证

本项目仅供学习和研究使用。

---

## 🤝 故障排查

| 问题 | 解决方案 |
|------|--------|
| 容器内找不到文件 | 检查 `-v` 挂载路径是否正确 |
| 向量加载失败 | 确保 `.npy` 文件格式和shape正确 |
| 请求超时 | 增加Nginx proxy_read_timeout |
| 内存溢出 | 减少text_chunks数量或分批加载 |
| GPU显存不足 | 用CPU模式或优化batch_size |

---

## 📧 支持

如有问题，请检查：
- Docker容器日志
- Nginx错误日志
- 各服务是否正常运行