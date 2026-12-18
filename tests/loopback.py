import json

from fastapi import Request
from fastapi.responses import StreamingResponse

from app import llm
from app.api import app


async def free(*args):
    pass


llm.KEY = "fixture"
llm.URL = "http://127.0.0.1:8123/v1"
llm.reserve = free
llm.settle = free


@app.post("/v1/chat/completions")
async def mock(request: Request):
    payload = await request.json()
    assert payload["stream"] and payload["tools"]
    first = payload["messages"][-1]["role"] == "user"

    def frame(delta, finish_reason=None):
        data = {
            "id": "chatcmpl-demo",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": payload["model"],
            "choices": [dict(index=0, delta=delta, finish_reason=finish_reason)],
        }
        if finish_reason:
            data["usage"] = {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30}
        return "data: " + json.dumps(data) + "\n\n"

    async def stream():
        yield frame({"role": "assistant"})
        if first:
            yield frame(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_demo",
                            "type": "function",
                            "function": {"name": "get_account", "arguments": "{}"},
                        }
                    ]
                }
            )
            yield frame({}, "tool_calls")
        else:
            assert payload["messages"][-1]["role"] == "tool"
            yield frame({"content": "Тестовый "})
            yield frame({"content": "ответ"})
            yield frame({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")
