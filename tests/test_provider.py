import uuid

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from openai import APIStatusError

from app import llm
from app.observe import Record


class FakeProvider:
    def __init__(self, status, partial=False):
        self.status = status
        self.partial = partial
        self.attempt = 0

    def bind_tools(self, tools):
        return self

    async def astream(self, messages):
        self.attempt += 1
        if self.attempt == 1:
            if self.partial:
                yield AIMessageChunk(content="часть")
            if not self.status:
                raise TimeoutError
            res = httpx.Response(self.status, request=httpx.Request("POST", "https://fixture.invalid"))
            raise APIStatusError("controlled", response=res, body=None)
        yield AIMessageChunk(
            content="ответ", usage_metadata={"input_tokens": 30, "output_tokens": 2, "total_tokens": 32}
        )


@pytest.mark.parametrize(
    "status,partial", [(429, False), (503, False), (0, False), (503, True), (400, False)]
)
async def test_failure(monkeypatch, status, partial):
    p = FakeProvider(status, partial)
    record = Record(uuid.uuid4().hex)
    router = llm.Router(record)
    monkeypatch.setattr(router, "client", lambda cap: p)

    async def free(*args):
        pass

    monkeypatch.setattr(llm, "reserve", free)
    monkeypatch.setattr(llm, "settle", free)
    out = []

    async def emit(text):
        out.append(text)

    if partial or status == 400:
        with pytest.raises(APIStatusError):
            await router.call([], [], emit)
        assert p.attempt == 1
        assert out == (["часть"] if partial else [])
    else:
        await router.call([], [], emit)
        assert out == ["ответ"] and p.attempt == 2
        assert record.data["retries"] == 1 and record.data["output_tokens"] == 2


async def test_budget():
    with pytest.raises(llm.Limit):
        await llm.reserve("test", 6, "simulator")
