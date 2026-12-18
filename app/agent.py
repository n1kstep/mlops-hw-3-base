from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from app.actions import proposal, remote
from app.core import (
    LIMIT,
    SEARCH,
    SYSTEM,
    Actor,
    Draft,
    Empty,
    Lookup,
    Message,
    Search,
    Status,
    connect,
    digest,
    dump,
    rows,
)
from app.llm import Limit, Router, Unavailable
from app.observe import Record
from app.retrieval import recall, search

SCHEMAS = {
    "search_knowledge": (Search, "Найти правила, справку или заметку по тексту запроса"),
    "get_account": (Empty, "Получить текущий тариф, квоту и регион организации"),
    "get_service_status": (Status, "Проверить сервис в регионе организации"),
    "get_ticket": (Lookup, "Проверить доступное обращение по номеру"),
    "prepare_ticket": (Draft, "Подготовить или заменить черновик обращения без отправки"),
}
TOOLS = [
    dict(type="function", function=dict(name=k, description=desc, parameters=cls.model_json_schema()))
    for k, (cls, desc) in SCHEMAS.items()
]


class State(TypedDict):
    messages: list
    calls: list


class Agent:
    def __init__(self, u: Actor, msg: Message, rec: Record, send, router=Router):
        self.u, self.msg, self.rec, self.send = u, msg, rec, send
        self.router = router(rec)
        self.seen = Counter()
        self.proposal = None
        self.answer = ""
        self.outage = False
        rec.data["schema"] = digest(dump(TOOLS))

    async def context(self, state):
        with self.rec.step("history") as log:
            async with await connect() as c:
                history = await rows(
                    c,
                    """SELECT question,answer FROM requests JOIN sessions USING(space,owner,sid,epoch)
                    WHERE space=%s AND owner=%s AND sid=%s AND status='completed'
                    ORDER BY started DESC LIMIT %s""",
                    *self.u.key,
                    self.msg.session,
                    SEARCH["history"],
                )
            log["size"] = len(history)
        with self.rec.step("memory") as log:
            memory = await recall(self.u, self.msg.text)
            log["facts"] = memory
        messages = [dict(role="system", content=SYSTEM)]
        for row in reversed(history):
            messages.extend(
                [
                    dict(role="user", content=row["question"]),
                    dict(role="assistant", content=row["answer"]),
                ]
            )
        messages.append(dict(role="user", content=dump({"memory": memory, "question": self.msg.text})))
        return {"messages": messages}

    async def emit(self, text):
        if not self.answer and not text.strip():
            return
        if not self.answer:
            self.rec.data["ttft_ms"] = self.rec.ms()
        self.answer += text
        await self.send("text", text)

    async def think(self, state):
        msgs = state["messages"]
        while (
            len(dump([msgs, TOOLS]).encode()) > LIMIT["input_bytes"]
            and len(msgs) > 3
            and msgs[2]["role"] == "assistant"
            and "tool_calls" not in msgs[2]
        ):
            del msgs[1:3]
        calls = await self.router.call(msgs, TOOLS, self.emit)
        if not calls and not self.answer:
            raise Unavailable("empty_answer")
        if calls:
            if self.answer:
                raise Unavailable("partial_response")
            msgs.append(
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[
                        dict(
                            id=t["id"],
                            type="function",
                            function=dict(name=t["name"], arguments=dump(t["args"])),
                        )
                        for t in calls
                    ],
                )
            )
        return {"messages": msgs, "calls": calls}

    async def execute(self, name, args):
        if name not in SCHEMAS:
            return {"error": "unknown_tool"}
        try:
            args = SCHEMAS[name][0].model_validate(args).model_dump()
        except ValidationError:
            return {"error": "invalid_arguments"}
        if name == "search_knowledge":
            with self.rec.step("retrieval") as log:
                result, meta = await search(self.u, args["query"])
                log.update(meta)
                return result
        if name == "prepare_ticket":
            if args["priority"] == "P1" and not self.outage == args["service_id"]:
                return {"error": "P1 requires verified outage"}
            self.proposal = proposal(args)
            return self.proposal
        result = await remote(self.u, name, args, self.rec)
        if name == "get_service_status" and result.get("status") == "outage":
            self.outage = args["service_id"]
        return result

    async def act(self, state):
        for call in state["calls"]:
            name, args = call["name"], call["args"]
            key = dump([name, args])
            self.seen[key] += 1
            if self.rec.data["tools"] >= LIMIT["tools"] or self.seen[key] > LIMIT["repeats"]:
                raise Limit("tool_budget")
            self.rec.data["tools"] += 1
            await self.send("tool", name)
            with self.rec.step("tool", name_id=name, args=args) as log:
                result = await self.execute(name, args)
                log["result"] = result
                if isinstance(result, dict) and "error" in result:
                    log["status"] = "rejected"
            state["messages"].append(dict(role="tool", tool_call_id=call["id"], content=dump(result)))
        return {"messages": state["messages"]}

    async def run(self):
        graph = StateGraph(State)
        for node in [self.context, self.think, self.act]:
            graph.add_node(node.__name__, node)
        graph.add_edge(START, "context")
        graph.add_edge("context", "think")
        graph.add_conditional_edges("think", lambda s: "act" if s["calls"] else END)
        graph.add_edge("act", "think")
        await graph.compile().ainvoke({"messages": [], "calls": []})
