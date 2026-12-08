"""The Ollama HTTP calls are replaced with fakes, so these tests run without a model server."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import requests

import chat
import utils
from config import CHAT_CONTEXT_TOKENS, CHAT_MODEL, OLLAMA_URL


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = str(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        return self._payload


def test_chat_response_sends_expected_request(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return FakeResponse({"message": {"content": "Signals and Systems is on Monday at 14:00."}})

    monkeypatch.setattr(chat.requests, "post", fake_post)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]

    answer = chat.generate_chat_response(
        "schedule context", history, "When is Signals and Systems?", hardcoded_list=["CI_3.02: Signals and systems"]
    )

    assert answer == "Signals and Systems is on Monday at 14:00."
    url, payload = calls[0]
    assert url == f"{OLLAMA_URL}/api/chat"
    assert payload["model"] == CHAT_MODEL
    assert payload["stream"] is False
    assert payload["options"]["num_ctx"] == CHAT_CONTEXT_TOKENS
    roles = [m["role"] for m in payload["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert payload["messages"][-1]["content"] == "When is Signals and Systems?"
    assert "CI_3.02: Signals and systems" in payload["messages"][0]["content"]


def test_chat_response_reports_unreachable_ollama(monkeypatch):
    def fake_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(chat.requests, "post", fake_post)
    answer = chat.generate_chat_response("", [], "hello")
    assert answer.startswith("❌ Chat Error: Could not connect to Ollama")


def test_chat_response_reports_a_slow_model_separately(monkeypatch):
    def fake_post(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("read timed out")

    monkeypatch.setattr(chat.requests, "post", fake_post)
    assert "took too long" in chat.generate_chat_response("", [], "hello")


def test_chat_response_handles_unexpected_payload(monkeypatch):
    monkeypatch.setattr(chat.requests, "post", lambda *a, **k: FakeResponse({"error": "model not found"}))
    assert chat.generate_chat_response("", [], "hello") == "❌ Chat Error: Unexpected response format from LLM"


def test_embeddings_are_requested_in_batches(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return FakeResponse({"embeddings": [[0.1, 0.2] for _ in json["input"]]})

    monkeypatch.setattr(utils.requests, "post", fake_post)
    monkeypatch.setattr(utils, "EMBED_BATCH_SIZE", 2)
    emb = utils.HttpOllamaEmbeddings(model="all-minilm")

    assert emb.embed_documents(["a", "b", "c"]) == [[0.1, 0.2]] * 3
    assert emb.embed_query("d") == [0.1, 0.2]
    assert [c[0] for c in calls] == [f"{OLLAMA_URL}/api/embed"] * 3
    assert [c[1]["input"] for c in calls] == [["a", "b"], ["c"], ["d"]]
    assert calls[0][1]["model"] == "all-minilm"


def test_embedding_errors_are_raised_not_hidden(monkeypatch):
    # an empty vector used to be returned here, and ChromaDB later failed with an unrelated-looking error
    monkeypatch.setattr(utils.requests, "post", lambda *a, **k: FakeResponse({}, status=500))
    with pytest.raises(RuntimeError, match="Ollama embedding request"):
        utils.HttpOllamaEmbeddings(model="all-minilm").embed_query("x")


def test_ollama_url_can_be_set_from_environment():
    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "OLLAMA_URL": "http://ollama:11434/"}
    out = subprocess.run(
        [sys.executable, "-c", "import config, utils; print(config.OLLAMA_URL); print(utils.OLLAMA_URL)"],
        cwd=root, env=env, capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["http://ollama:11434", "http://ollama:11434"]


class FakeVectorStore:
    def __init__(self, sections):
        self.sections = sections

    def get(self, where):
        code = where["code"]
        docs = [(text, {"code": c}) for c, text in self.sections if c == code]
        return {"documents": [d[0] for d in docs], "metadatas": [d[1] for d in docs]}


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return ["search result"]


def test_module_details_come_from_its_own_handbook_section():
    store = FakeVectorStore([("CI_3.09", "Data science section"), ("CI_3.03", "Data management section")])
    retriever = FakeRetriever()
    docs = utils.handbook_docs_for_module(store, retriever, "CI_3.09", "Data science")
    assert [d.page_content for d in docs] == ["Data science section"]
    assert retriever.queries == []


def test_module_details_fall_back_to_search_without_a_section():
    retriever = FakeRetriever()
    docs = utils.handbook_docs_for_module(FakeVectorStore([]), retriever, "CI_9.99", "Unknown")
    assert docs == ["search result"]
    assert retriever.queries == ["CI_9.99 Unknown"]
