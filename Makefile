# AsOf Retrieval: Quickstart path.
#
# Rebuilds everything from the corpus, questions and relevance labels that are
# committed to the repo. Every step is free and deterministic. Run them in order,
# or run `make all`.
#
# This file deliberately has no targets for the from-scratch path (scraping
# sources, re-fetching Kalshi questions, paid Claude labeling). See the README.

SHELL := /bin/bash

PYTHON_BOOT ?= python3.11
VENV        := .venv
PY          := $(VENV)/bin/python
SYSTEMS     := bm25 bm25_decay rm3 hybrid
RUN_FILES   := $(addprefix runs/,$(addsuffix .txt,$(SYSTEMS)))

# Java 21 for Pyserini. Precedence: command line (make JAVA_HOME=...), then the
# environment, then macOS java_home, then the Homebrew openjdk@21 path.
JAVA_HOME ?= $(shell /usr/libexec/java_home -v 21 2>/dev/null || echo /opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home)
export JAVA_HOME

# Prerequisite guards: stop with a hint instead of running earlier steps.
need_venv  = @test -x $(PY) || { echo "error: $(VENV)/ not found. Run 'make setup' first."; exit 1; }
need_java  = @test -x "$(JAVA_HOME)/bin/java" || { echo "error: no Java at JAVA_HOME=$(JAVA_HOME). Install Java 21 (brew install openjdk@21) or pass JAVA_HOME=/path/to/jdk21."; exit 1; }
need_index = @test -d indexes/lucene || { echo "error: indexes/ not built. Run 'make index' first."; exit 1; }
need_runs  = @for f in $(RUN_FILES); do test -f $$f || { echo "error: $$f missing. Run 'make runs' first."; exit 1; }; done
need_qrels = @test -f data/qrels.txt || { echo "error: data/qrels.txt missing. Run 'make qrels' first."; exit 1; }

.DEFAULT_GOAL := help
.PHONY: help check setup index runs qrels eval serve all clean

help:
	@echo "AsOf Retrieval: Quickstart (run the steps in order, or 'make all')"
	@echo ""
	@echo "  0. make check   Python 3.11 and Java 21 are available"
	@echo "  1. make setup   create $(VENV)/ and install requirements.txt"
	@echo "  2. make index   build the Lucene index and passage embeddings -> indexes/"
	@echo "  3. make runs    run all 4 systems on the 59 questions -> runs/<system>.txt"
	@echo "  4. make qrels   committed labels -> data/qrels.txt"
	@echo "  5. make eval    P@10 / NDCG@10 + significance -> results/"
	@echo "  6. make serve   web app at http://127.0.0.1:8000"
	@echo ""
	@echo "     make all     steps 0-5 (then start the UI with 'make serve')"
	@echo "     make clean   delete indexes/ and runs/ (data/ and results/ are kept)"
	@echo ""
	@echo "Rebuilding the corpus, questions or labels from scratch involves scraping"
	@echo "and paid Claude API calls, so it has no make targets. See the README."

check:
	@command -v $(PYTHON_BOOT) >/dev/null || { echo "error: $(PYTHON_BOOT) not found. Install Python 3.11 or pass PYTHON_BOOT=/path/to/python3.11."; exit 1; }
	@echo "ok: $$($(PYTHON_BOOT) --version) ($$(command -v $(PYTHON_BOOT)))"
	$(need_java)
	@"$(JAVA_HOME)/bin/java" -version 2>&1 | head -1 | grep -q '"21' || { echo "error: Java at $(JAVA_HOME) is not version 21:"; "$(JAVA_HOME)/bin/java" -version 2>&1 | head -1; exit 1; }
	@echo "ok: Java 21 at $(JAVA_HOME)"

setup:
	@test -d $(VENV) || $(PYTHON_BOOT) -m venv $(VENV)
	$(PY) -m pip install --quiet --upgrade pip
	$(PY) -m pip install -r requirements.txt

index:
	$(need_venv)
	$(need_java)
	$(PY) -m retrieval.build_index --force

runs:
	$(need_venv)
	$(need_java)
	$(need_index)
	@mkdir -p runs
	@for s in $(SYSTEMS); do \
		echo "== $$s"; \
		$(PY) -m retrieval.search --queries data/queries.jsonl --system $$s --run runs/$$s.txt || exit 1; \
	done

qrels:
	$(need_venv)
	$(PY) -m retrieval.judgments qrels

eval:
	$(need_venv)
	$(need_runs)
	$(need_qrels)
	$(PY) -m retrieval.evaluate

serve:
	$(need_venv)
	$(need_java)
	$(need_index)
	$(PY) -m web.app

all: check setup index runs qrels eval
	@echo ""
	@echo "Done. Results are in results/evaluation.md. Start the search UI with: make serve"

clean:
	rm -rf indexes runs
