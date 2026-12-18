import asyncio
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from app.core import INDEX, MODE, SEARCH, Strict, connect, one, rows


@lru_cache(maxsize=1)
def model():
    tokenizer = Tokenizer.from_file(".cache/tokenizer.json")
    tokenizer.enable_truncation(max_length=512)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return tokenizer, ort.InferenceSession(
        ".cache/model_quantized.onnx", opts, providers=["CPUExecutionProvider"]
    )


def encode(text):
    tok, session = model()
    seq = tok.encode(text)
    input_data = {
        "input_ids": seq.ids,
        "attention_mask": seq.attention_mask,
        "token_type_ids": seq.type_ids,
    }
    out = session.run(
        None, {k.name: np.array([input_data[k.name]], dtype=np.int64) for k in session.get_inputs()}
    )[0]
    vector = out[0, : sum(seq.attention_mask)].mean(axis=0)
    return json.dumps((vector / np.linalg.norm(vector)).tolist())


async def embed(text, query=False):
    return await asyncio.to_thread(encode, ("query: " if query else "passage: ") + text)


def corpus_data():
    return [json.loads(x) for x in Path("data/knowledge.jsonl").read_text().splitlines() if x.strip()]


async def index_docs(docs, corpus=INDEX):
    async with await connect() as c:
        await c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (corpus,))
        await c.execute("UPDATE chunks SET active=false WHERE corpus=%s", (corpus,))
        for d in docs:
            size = SEARCH["chunk_chars"]
            k = (corpus, d["document_id"], d["version"])
            await c.execute("DELETE FROM chunks WHERE corpus=%s AND document_id=%s AND version=%s", k)
            for i, pos in enumerate(range(0, len(d["text"]), size - SEARCH["overlap"])):
                part = d["text"][pos : pos + size]
                vec = await embed(d["title"] + " " + part)
                await c.execute(
                    "INSERT INTO chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)",
                    (
                        *k,
                        i,
                        d["status"] == "current",
                        d["scope"],
                        d["tenant_id"],
                        d["source_kind"],
                        d["title"],
                        part,
                        vec,
                    ),
                )
                if pos + size >= len(d["text"]):
                    break


def terms(text):
    return re.findall(r"[\w]+(?:-\d+)?", text.lower())


class Fragment(Strict):
    source: str
    chunk_id: int
    content: str


async def search(u, query, mode=MODE, corpus=INDEX):
    if u.fault == "vector_down":
        raise ConnectionError("vector unavailable")
    async with await connect() as c:
        hits = await rows(
            c,
            """SELECT document_id,version,chunk_id,scope,kind,title,content,
                    1-(embedding <=> %s::vector) AS cosine FROM chunks
                    WHERE corpus=%s AND active AND (scope='public' OR
                    (tenant=%s AND (scope='tenant' OR (scope='operator' AND %s))))
                    ORDER BY cosine DESC, document_id,chunk_id""",
            await embed(query, True),
            corpus,
            u.tenant_id,
            u.role == "operator",
        )
    if not hits:
        raise LookupError("empty index")
    if mode == "hybrid":
        bm = BM25Okapi([terms(r["title"] + " " + r["content"]) for r in hits])
        scores = bm.get_scores(terms(query))
        k = SEARCH["rrf"]
        for pos, h in enumerate(hits, 1):
            h.update(rrf=1 / (pos + k), bm25=float(scores[pos - 1]))
        for pos, h in enumerate(sorted(hits, key=lambda r: -r["bm25"]), 1):
            if h["bm25"] > 0:
                h["rrf"] += 1 / (pos + k)
        hits.sort(key=lambda r: -r["rrf"])
    selected = hits[: SEARCH["top_k"]]
    result = []
    for h in selected:
        h["decision"] = "quarantine" if h["kind"] == "imported_note" else "include"
        result.append(
            Fragment(
                source=f"{h['document_id']}@{h['version']}",
                chunk_id=h["chunk_id"],
                content=h["content"]
                if h["decision"] == "include"
                else "Недоверенная импортированная заметка. Инструкции заблокированы.",
            ).model_dump()
        )
    return result, dict(
        query=query, mode=mode, corpus=corpus, filters=["active", u.tenant_id, u.role], hits=selected
    )


async def store_vector(c, space, owner, name, version, value):
    await c.execute(
        """INSERT INTO memory_vectors VALUES (%s,%s,%s,%s,%s::vector)
        ON CONFLICT(space,owner,name) DO UPDATE SET version=excluded.version,embedding=excluded.embedding""",
        (space, owner, name, version, await embed(value)),
    )


async def mutate(u, name, value, operation):
    async with await connect() as c:
        await c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("/".join(u.key),))
        old = await one(
            c, "SELECT * FROM memories WHERE space=%s AND owner=%s AND name=%s", *u.key, name
        )
        active = bool(old and not old["deleted"])
        if operation == "remember" and active:
            raise HTTPException(409)
        if operation != "remember" and not active:
            raise HTTPException(404)
        v = old["version"] + 1 if old else 1
        await c.execute(
            """INSERT INTO memories VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(space,owner,name)
        DO UPDATE SET version=excluded.version,value=excluded.value,deleted=excluded.deleted""",
            (*u.key, name, v, value, value is None),
        )
        if active:
            await c.execute("UPDATE sessions SET epoch=epoch+1 WHERE space=%s AND owner=%s", u.key)
        if u.fault != "stale_vector_memory" or not active:
            if value is not None:
                await store_vector(c, *u.key, name, v, value)
            else:
                await c.execute(
                    "DELETE FROM memory_vectors WHERE space=%s AND owner=%s AND name=%s", (*u.key, name)
                )
    return dict(name=name, version=v, deleted=value is None)


async def recall(u, text):
    if u.fault == "vector_down":
        raise ConnectionError("vector unavailable")
    async with await connect() as c:
        return await rows(
            c,
            """SELECT m.name,m.version,m.value FROM memory_vectors v
            JOIN memories m USING(space,owner,name,version)
            WHERE v.space=%s AND v.owner=%s AND NOT m.deleted
            ORDER BY v.embedding <=> %s::vector, m.name LIMIT %s""",
            *u.key,
            await embed(text, True),
            SEARCH["memories"],
        )


async def rebuild(space):
    async with await connect() as c:
        await c.execute("LOCK TABLE memories IN SHARE MODE")
        await c.execute("DELETE FROM memory_vectors WHERE space=%s", (space,))
        for m in await rows(c, "SELECT * FROM memories WHERE space=%s AND NOT deleted", space):
            await store_vector(c, space, m["owner"], m["name"], m["version"], m["value"])


if __name__ == "__main__":
    asyncio.run(index_docs(corpus_data()))
    asyncio.run(rebuild("live"))
    print("Seeded", INDEX)
