import copy
import json
import os
import re
import time
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.core import KEY, LAB, TOKENS, VERSION, dump

provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}))
if os.getenv("OTEL_URL"):
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=os.environ["OTEL_URL"])))
tracer = provider.get_tracer("support")


def safe(data):
    s = dump(data)
    for secret in [KEY, LAB, *TOKENS.values()]:
        if secret:
            s = s.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[secret]")
    s = re.sub(r"(?i)(bearer +|sk-)[a-z0-9._-]+", "[secret]", s)
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email]", s)
    return json.loads(s)


class Record:
    def __init__(self, rid):
        self.start = time.perf_counter()
        self.data = dict(
            request_id=rid,
            versions=VERSION,
            steps=[],
            ttft_ms=None,
            cost_usd=0.0,
            input_tokens=0,
            output_tokens=0,
            llm_calls=0,
            tools=0,
            retries=0,
        )

    def ms(self):
        return round((time.perf_counter() - self.start) * 1000, 2)

    @contextmanager
    def step(self, name, **attrs):
        with tracer.start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        ) as span:
            self.data["trace_id"] = format(span.get_span_context().trace_id, "032x")
            event = dict(stage=name, start_ms=self.ms(), status="ok", **copy.deepcopy(attrs))
            self.data["steps"].append(event)
            try:
                yield event
            except BaseException as e:
                event.update(status="error", error=type(e).__name__)
                span.set_status(trace.StatusCode.ERROR)
                raise
            finally:
                event["ms"] = round(self.ms() - event["start_ms"], 2)
                span.set_attribute("request_id", self.data["request_id"])
                span.set_attribute("profile", VERSION["profile"])
                span.set_attribute("details", dump(safe(event)))
