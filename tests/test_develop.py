"""The Enrich dialog's first step: one prompt, developed a round at a time.

What is pinned here is the wiring the dialog depends on -- what reaches the
LLM in each round and what comes back into the prompt box. What the LLM does
with a direction is read off its output by scripts/probe_develop_prompts.py.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm import LlmError, OllamaClient
from app.sessions import Store


def _stub(monkeypatch, seen, prompt="a fox asleep in blue-hour snow"):
    async def fake(self, system, user, images=None, **kw):
        seen.update(system=system, user=user)
        return {"variants": [{"prompt": prompt, "negative_prompt": "blurry"}]}
    monkeypatch.setattr(OllamaClient, "_chat_json", fake)


def test_the_first_round_writes_from_the_words(monkeypatch):
    """The dialog opens with the author's words in the prompt box, and a box
    that still holds them verbatim is no prompt yet: told to keep it "word for
    word", the LLM would hand the words straight back."""
    seen: dict = {}
    _stub(monkeypatch, seen)
    client = OllamaClient("http://x", "m")

    got = asyncio.run(client.develop("a fox in snow", prompt="a fox in snow "))
    assert "none yet" in seen["user"]
    assert "Directions already applied" not in seen["user"]
    assert got.prompt == "a fox asleep in blue-hour snow"
    assert got.negative_prompt == "blurry"  # the page ignores it; the box has its own


def test_a_later_round_carries_the_prompt_and_every_direction(monkeypatch):
    seen: dict = {}
    _stub(monkeypatch, seen)
    client = OllamaClient("http://x", "m")

    asyncio.run(client.develop(
        "a fox in snow", prompt="A red fox, HAND EDITED, curled in snow",
        direction="tighter on the face", earlier=["colder, blue hour", "  "],
    ))
    user = seen["user"]
    assert "HAND EDITED" in user              # the box as it stands, not a copy
    assert "- colder, blue hour" in user      # still applied
    assert user.count("\n- ") == 1            # the blank one is not a direction
    assert user.index("colder") < user.index("tighter on the face")
    assert "WINS every conflict" in seen["system"]


def test_no_opener_is_written_into_the_box(monkeypatch):
    """The box goes to every selected model and each gets its own opener at
    generate time; one written in here would be the wrong one for the rest."""
    seen: dict = {}
    _stub(monkeypatch, seen)
    client = OllamaClient("http://x", "m")

    got = asyncio.run(client.develop("a girl", style="tags"))
    assert not got.prompt.startswith("masterpiece")
    assert "do not open with quality tags" in seen["system"]
    assert "1girl" in seen["system"]


def test_an_artist_named_in_a_direction_is_kept(monkeypatch):
    """A direction is the author's own words as much as the first line is."""
    seen: dict = {}
    _stub(monkeypatch, seen,
          prompt="1girl in a garden, in the style of Alphonse Mucha, art by WLOP")
    client = OllamaClient("http://x", "m")

    got = asyncio.run(client.develop(
        "a girl in a garden", prompt="1girl in a garden",
        direction="make it look like Alphonse Mucha", style="tags",
    ))
    assert "Alphonse Mucha" in got.prompt
    assert "WLOP" not in got.prompt


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "store", Store(tmp_path))
    with TestClient(main.app, raise_server_exceptions=False) as c:
        yield c


def _models(style):
    return [k for k, m in main.registry.models.items() if m.prompt_style == style]


def test_the_route_writes_tags_only_when_every_model_reads_them(api, monkeypatch):
    calls = []

    async def fake(words, prompt, direction, earlier, style, guidance, budget):
        calls.append(style)
        return main.PromptVariant(prompt="p")

    monkeypatch.setattr(main.llm, "develop", fake)
    tags, prose = _models("tags"), _models("prose")
    if not tags or not prose:
        pytest.skip("needs a tag model and a prose model in the registry")
    for keys in ([tags[0]], [prose[0]], [tags[0], prose[0]]):
        resp = api.post("/api/develop", json={"words": "a fox", "model_keys": keys})
        assert resp.status_code == 200, resp.text
    assert calls == ["tags", "prose", "prose"]


def test_the_route_answers_503_with_the_reason(api, monkeypatch):
    async def boom(*a, **kw):
        raise LlmError("Ollama (gemma3:12b): no reply within 300s. Try again.")

    monkeypatch.setattr(main.llm, "develop", boom)
    resp = api.post("/api/develop", json={"words": "a fox"})
    assert resp.status_code == 503
    assert resp.json()["retry"] is True
