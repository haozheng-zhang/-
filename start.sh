#!/bin/bash

set -e

# 后台启动RAG检索服务（端口8000）
echo "[1/2] 启动RAG检索服务 (rag_api.py:8000)..."
python rag_api.py &
RAG_PID=$!
echo "✓ RAG检索服务已启动，PID: $RAG_PID"

# 等待RAG服务启动完成
sleep 3

# 前台启动中间层适配服务（端口8088）
echo "[2/2] 启动中间层适配服务 (middle.py:8088)..."
python middle.py &
MIDDLE_PID=$!
echo "✓ 中间层服务已启动，PID: $MIDDLE_PID"