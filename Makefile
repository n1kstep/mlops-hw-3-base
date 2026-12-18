CONFIG ?= baseline
CONCURRENCY ?= 4
export CONFIG
export REVISION := $(shell git log -1 --format=%h -- app configs data tools tests Dockerfile Makefile compose.yaml pyproject.toml uv.lock 2>/dev/null || echo archive)
DC = docker compose
EXEC = $(DC) exec -T app
RUN = $(DC) run --no-deps --rm -T app
.PHONY: init up seed health down clean test eval dev load release retrieval switch demo compare review
init:
	python3 tools/init_env.py
up: init
	$(DC) build app
	$(DC) up -d --wait --no-build
seed:
	$(EXEC) python -m app.retrieval
	$(DC) exec -T domain python -c "import asyncio;from app.domain import seed;asyncio.run(seed())"
health:
	$(EXEC) python -c "import httpx; r=httpx.get('http://localhost:8000/health',timeout=20).raise_for_status().json(); print(r); assert r['domain'] and r['traces']"
test:
	$(EXEC) python tools/validate_data.py
	$(DC) run --no-deps --rm -T -e OPENROUTER_API_KEY= app python -m pytest -q
eval dev:
	$(RUN) python -m tools.experiment $@
load:
	$(RUN) python -m tools.experiment load --concurrency $(CONCURRENCY)
release: test
compare review release:
	$(RUN) python -m tools.report $@
switch:
	$(DC) up -d --no-deps --no-build --wait app
demo:
	$(RUN) python -m tools.experiment demo
down:
	$(DC) down
clean:
	$(DC) down -v

retrieval:
	$(RUN) python -m tools.experiment retrieval

-include Makefile.local
