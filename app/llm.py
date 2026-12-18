import asyncio
import uuid

from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError

from app.core import CFG, KEY, LIMIT, MODEL, URL, connect, dump, one
from app.observe import Record


class Limit(Exception):
    pass


class Unavailable(Exception):
    pass


def price(model, in_tokens, out_tokens):
    a, b = CFG["rates"][model]
    return (in_tokens * a + out_tokens * b) / 1_000_000


async def reserve(ref, amount, purpose):
    lease = uuid.uuid4().hex
    async with await connect() as c:
        await c.execute("SELECT pg_advisory_xact_lock(512920)")
        spent = await one(c, "SELECT coalesce(sum(usd),0) AS total FROM spend")
        if float(spent["total"]) + amount > LIMIT["usd"]:
            raise Limit("budget_usd")
        await c.execute(
            "INSERT INTO spend(id,ref,purpose,usd) VALUES (%s,%s,%s,%s)", (lease, ref, purpose, amount)
        )
    return lease


async def settle(lease, amount):
    async with await connect() as c:
        await c.execute("UPDATE spend SET usd=%s,settled=true WHERE id=%s", (amount, lease))


class Router:
    def __init__(self, rec: Record, model=MODEL, purpose="agent"):
        self.rec, self.model, self.purpose = rec, model, purpose
        self.left = LIMIT["output_tokens"]
        self.input_left = LIMIT["total_input_bytes"]

    def client(self, max_tokens):
        if not KEY or self.model not in CFG["rates"]:
            raise Unavailable("key or rate missing")
        return ChatOpenAI(
            model=self.model,
            api_key=KEY,
            base_url=URL,
            timeout=LIMIT["llm_timeout_s"],
            max_retries=0,
            max_tokens=max_tokens,
            stream_usage=True,
            **CFG["generation"],
        )

    async def call(self, messages, tools, emit):
        data = self.rec.data
        size = len(dump([messages, tools]).encode())
        for attempt in range(LIMIT["retries"] + 1):
            if (
                size > min(self.input_left, LIMIT["input_bytes"])
                or data["llm_calls"] >= LIMIT["calls"]
                or self.left < 40
            ):
                raise Limit("model_budget")
            cap = min(self.left, LIMIT["per_call"])
            client = self.client(cap)
            if tools:
                client = client.bind_tools(tools)
            elif self.purpose == "judge":
                client = client.bind(response_format={"type": "json_object"})
            bound = price(self.model, size + 2048, cap)
            lease = await reserve(data["request_id"], bound, self.purpose)
            data["llm_calls"] += 1
            self.input_left -= size
            sent = False
            chunk = None
            usage = None
            start = self.rec.ms()
            with self.rec.step(
                "llm",
                model=self.model,
                attempt=attempt,
                parameters=CFG["generation"],
                max_tokens=cap,
                first_chunk_ms=None,
                cost_usd=bound,
                accounting="reservation",
                context=messages,
            ) as log:
                try:
                    async with asyncio.timeout(LIMIT["llm_timeout_s"]):
                        async for part in client.astream(messages):
                            if (part.content or part.tool_call_chunks) and log["first_chunk_ms"] is None:
                                log["first_chunk_ms"] = self.rec.ms() - start
                            chunk = part if chunk is None else chunk + part
                            if part.usage_metadata:
                                usage = part.usage_metadata
                            if (
                                part.content
                                and isinstance(part.content, str)
                                and not (chunk.tool_call_chunks or chunk.invalid_tool_calls)
                            ):
                                sent = True
                                await emit(part.content)
                    if chunk is None or chunk.invalid_tool_calls or (sent and chunk.tool_calls):
                        raise Unavailable("malformed_response")
                    if chunk.response_metadata.get("finish_reason") in (
                        "length",
                        "content_filter",
                        "error",
                    ):
                        raise Limit("model_truncated")
                    return chunk.tool_calls
                except (APIStatusError, APIConnectionError, TimeoutError) as e:
                    code = getattr(e, "status_code", 0)
                    log.update(status="error", http=code, error=type(e).__name__)
                    if sent or attempt >= LIMIT["retries"] or (code and code != 429 and code < 500):
                        raise
                    data["retries"] += 1
                    await asyncio.sleep(0.4 * (attempt + 1))
                finally:
                    if usage:
                        a, b = usage["input_tokens"], usage["output_tokens"]
                        usd = price(self.model, a, b)
                        log.update(
                            input_tokens=a,
                            output_tokens=b,
                            cost_usd=usd,
                            accounting="estimated_from_usage",
                        )
                        data["input_tokens"] += a
                        data["output_tokens"] += b
                        self.left -= b
                        await asyncio.shield(settle(lease, usd))
                    else:
                        self.left -= cap
                        log["usage_unavailable"] = True
                    data["cost_usd"] += log["cost_usd"]
