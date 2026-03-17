from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
import requests
import logging
import json

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


RAG_API_URL = "http://127.0.0.1:8000/retrieve"
DEEPSEEK_API_KEY = "sk-5200045ee71f4a188355514275d35d9e"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

app = FastAPI(title="通义灵眸无鉴权适配中间层 - OpenAI兼容")


def rag_deepseek_stream(user_query: str, system_prompt: str):
    """RAG增强的DeepSeek流式响应生成器 - OpenAI兼容格式"""
    import time

    # 生成唯一的completion ID
    completion_id = f"chatcmpl-{int(time.time())}"
    created_timestamp = int(time.time())

    # 调用RAG服务获取上下文
    try:
        logger.debug(f"调用RAG接口：{RAG_API_URL}，查询：{user_query}")
        rag_res = requests.post(
            RAG_API_URL,
            json={"user_query": user_query},
            timeout=30
        )
        rag_res.raise_for_status()
        rag_result = rag_res.json()
        enhanced_context = rag_result.get("data", "")
        logger.debug(f"RAG返回上下文长度：{len(enhanced_context)}")
    except Exception as e:
        logger.error(f"RAG调用失败：{str(e)}")
        # OpenAI格式的错误响应
        error_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_timestamp,
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "delta": {"content": f"[错误] RAG检索失败：{str(e)}"},
                "finish_reason": "stop"
            }]
        }
        yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # 调用DeepSeek流式接口
    try:
        deepseek_payload = {
            "model": "deepseek-chat",
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_prompt}\n基于以下内容回答：{enhanced_context}"
                },
                {"role": "user", "content": user_query}
            ],
            "temperature": 0.7,
            "stream": True
        }

        logger.debug(f"调用DeepSeek API")

        deepseek_res = requests.post(
            DEEPSEEK_API_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
            },
            json=deepseek_payload,
            stream=True,
            timeout=60
        )
        deepseek_res.raise_for_status()

        full_content = ""
        chunk_count = 0

        # 处理DeepSeek SSE流式响应，转换为OpenAI格式
        for chunk in deepseek_res.iter_lines(decode_unicode=True):
            if chunk:
                if chunk.startswith("data: "):
                    chunk = chunk[6:]  # 去掉 "data: " 前缀
                if chunk == "[DONE]":
                    logger.debug("收到DeepSeek [DONE]标记")
                    continue
                try:
                    chunk_data = json.loads(chunk)
                    delta_content = chunk_data["choices"][0]["delta"].get("content")
                    if delta_content:
                        full_content += delta_content
                        chunk_count += 1

                        # OpenAI标准格式
                        openai_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_timestamp,
                            "model": "deepseek-chat",
                            "choices": [{
                                "index": 0,
                                "delta": {"content": delta_content},
                                "finish_reason": None
                            }]
                        }
                        yield f"data: {json.dumps(openai_chunk, ensure_ascii=False)}\n\n"
                except json.JSONDecodeError as e:
                    logger.warning(f"解析DeepSeek片段失败：{str(e)}，内容：{chunk[:100]}")
                    continue
                except (KeyError, IndexError) as e:
                    logger.warning(f"提取delta content失败：{str(e)}，chunk: {chunk[:100]}")
                    continue

        logger.info(f"DeepSeek流式响应完成，共{chunk_count}个chunk，总长度：{len(full_content)}")

        # 发送完成标记（OpenAI格式）
        final_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_timestamp,
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        }
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    except requests.RequestException as e:
        logger.error(f"DeepSeek网络请求失败：{str(e)}")
        error_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_timestamp,
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "delta": {"content": f"[错误] 回答生成失败：{str(e)}"},
                "finish_reason": "stop"
            }]
        }
        yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error(f"DeepSeek调用异常：{str(e)}", exc_info=True)
        error_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_timestamp,
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "delta": {"content": f"[错误] 服务异常：{str(e)}"},
                "finish_reason": "stop"
            }]
        }
        yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"


@app.post("/tongyi/chat")
async def tongyi_chat(request: Request):
    """
    通义灵眸聊天接口 - OpenAI兼容格式
    """
    logger.info(f"收到POST请求：/tongyi/chat")
    logger.info(f"Content-Type: {request.headers.get('content-type')}")

    try:
        # 获取原始请求体
        raw_body = await request.body()
        logger.info(f"原始请求体长度: {len(raw_body)}")
        logger.debug(f"原始请求体内容: {raw_body[:500]}")

        # 如果请求体为空（健康检查/链路测试）
        if not raw_body:
            logger.warning("请求体为空，可能是健康检查，返回200成功")
            # 返回简单的健康检查响应（非流式）
            return JSONResponse(
                status_code=200,
                content={
                    "status": "ok",
                    "message": "健康检查通过"
                }
            )

        # 解析为dict
        try:
            body_str = raw_body.decode('utf-8')
            logger.debug(f"解码后的字符串: {body_str[:500]}")
            body = json.loads(body_str)
            logger.info(f"解析后的JSON keys: {list(body.keys())}")
        except UnicodeDecodeError as e:
            logger.error(f"UTF-8解码失败：{str(e)}")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": f"请求体编码错误：{str(e)}",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "invalid_encoding"
                    }
                }
            )
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败：{str(e)}")
            logger.error(f"失败的内容: {body_str[:500]}")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": f"JSON格式错误：{str(e)}",
                        "type": "invalid_request_error",
                        "param": None,
                        "code": "invalid_json"
                    }
                }
            )

        # 基本验证
        if "messages" not in body:
            logger.error("请求中缺少messages字段")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "请求中缺少messages字段",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "missing_required_parameter"
                    }
                }
            )

        messages = body.get("messages", [])
        if not isinstance(messages, list) or len(messages) == 0:
            logger.error(f"messages格式错误，类型：{type(messages)}")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "messages必须是非空数组",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "invalid_type"
                    }
                }
            )

        logger.info(f"收到{len(messages)}条消息")

        # 提取system指令和用户问题
        system_prompt = ""
        user_query = ""

        for msg in messages:
            if not isinstance(msg, dict):
                logger.warning(f"跳过非dict类型的消息：{type(msg)}")
                continue

            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                system_prompt = content
                logger.debug(f"提取到system prompt长度: {len(content)}")
            elif role == "user":
                user_query = content
                logger.info(f"提取到user query: {content[:100]}")

        if not user_query:
            logger.error("未找到用户问题")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "请求中未找到role为user的消息",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "missing_user_message"
                    }
                }
            )

        logger.info(f"开始处理，system_prompt长度：{len(system_prompt)}, user_query长度：{len(user_query)}")

        # 返回流式响应
        return StreamingResponse(
            rag_deepseek_stream(user_query, system_prompt),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"  # 禁用nginx缓冲
            }
        )

    except Exception as e:
        logger.error(f"请求处理失败：{str(e)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": f"服务异常：{str(e)}",
                    "type": "server_error",
                    "param": None,
                    "code": "internal_server_error"
                }
            }
        )


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "ok", "service": "tongyi-adapter"}


@app.get("/")
async def root():
    """根路径"""
    return {
        "service": "通义灵眸无鉴权适配中间层",
        "version": "3.0-debug",
        "endpoints": {
            "chat": "POST /tongyi/chat",
            "health": "GET /health",
            "docs": "GET /docs"
        }
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("启动通义灵眸适配服务...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8088,
        log_level="debug"
    )
