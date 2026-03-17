
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import re
import torch
from transformers import AutoTokenizer, AutoModel
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 初始化日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_service")


# 1. 语义搜索函数（直接写在当前文件里）
def semantic_search(query, text_chunks, text_embeddings, tokenizer, model, k=8):
    # 生成查询的嵌入向量
    with torch.no_grad():
        query_input = tokenizer(
            query,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        query_emb = model(**query_input).last_hidden_state[:, 0, :].numpy()

    # 计算相似度并取top k
    sim_scores = cosine_similarity(query_emb, text_embeddings)[0]
    top_indices = sim_scores.argsort()[-k:][::-1]
    return [text_chunks[i] for i in top_indices]


# 2. 加载知识库和模型（确保文件在当前目录）
def load_resources():
    # 加载文本片段
    try:
        with open("ye_all_data_chunks.json", "r", encoding="utf-8") as f:
            text_chunks = json.load(f)
    except FileNotFoundError:
        logger.error("缺少文件：ye_all_data_chunks.json")
        raise

    # 加载嵌入向量
    try:
        embeddings = np.load("ye_all_data_embeddings.npy")
    except FileNotFoundError:
        logger.error("缺少文件：ye_all_data_embeddings.npy")
        raise

    # 加载BGE模型
    tokenizer = AutoTokenizer.from_pretrained("./bge-large-zh-v1.5")
    model = AutoModel.from_pretrained("./bge-large-zh-v1.5")
    model.eval()

    return text_chunks, embeddings, tokenizer, model


# 3. 加载资源
text_chunks, embeddings, tokenizer, model = load_resources()


# 4. RAG检索逻辑
def rag_retrieve(user_query):
    top_chunks = semantic_search(
        query=user_query,
        text_chunks=text_chunks,
        text_embeddings=embeddings,
        tokenizer=tokenizer,
        model=model
    )
    # 格式化结果
    context = "RAG检索结果（top8）：\n"
    for i, chunk in enumerate(top_chunks, 1):
        context += f"\n【结果{i}】\n{chunk}"
    return context


# 5. FastAPI接口
app = FastAPI(title="RAG检索接口")


class QueryRequest(BaseModel):
    user_query: str


class QueryResponse(BaseModel):
    code: int = 200
    data: str


@app.post("/retrieve", response_model=QueryResponse)
async def api_retrieve(request: QueryRequest):
    try:
        result = rag_retrieve(request.user_query)
        return QueryResponse(data=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 启动服务
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)