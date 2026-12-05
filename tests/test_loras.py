"""Style and character LoRAs picked per picture (app/loras.py, main.added_loras).

What is worth pinning: only what Draw Things says fits a model is offered and
accepted; a Civitai identity is only taken when it is certainly this file; a
pick is recorded as the user's and every pass made from the picture keeps it;
and the trigger words land in the prompt once, after the opener.
"""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import loras, main
from app.registry import CONFIG_PATH, load_registry
from app.schemas import LoraSpec, ModelSpec, StageSpec
from app.sessions import Store
from app.settings import SettingsStore

SDXL, ANIMA = "sdxl_base_v0.9", "cosmos2.5_2b"
ELAINA = "elaina_lora_f16.ckpt"
INK = "ink_style_lora_f16.ckpt"
HIFUMI = "hifumi_anima_v3_lora_f16.ckpt"
DMD2 = "dmd2_sdxl_4_step_lora_f16.ckpt"
FIXED = "detail_tweaker_lora_f16.ckpt"


@pytest.fixture
def dt(tmp_path, monkeypatch):
    """A Draw Things models folder and catalogue cache, with files on disk."""
    models = tmp_path / "Models"
    cat = tmp_path / "net"
    models.mkdir()
    cat.mkdir()
    (models / "custom_lora.json").write_text(json.dumps([
        {"file": ELAINA, "version": SDXL, "name": "Elaina", "prefix": ""},
        {"file": INK, "version": SDXL, "name": "Ink style", "prefix": "inkstyle",
         "weight": {"value": 0.8, "lower_bound": 0, "upper_bound": 1.5}},
        {"file": HIFUMI, "version": ANIMA, "name": "Hifumi_anima_v3"},
        {"file": FIXED, "version": SDXL, "name": "Detail tweaker"},
        # listed, never downloaded: not offered
        {"file": "gone_lora_f16.ckpt", "version": SDXL, "name": "Gone"},
    ]))
    (cat / "loras.json").write_text(json.dumps([
        {"file": DMD2, "version": SDXL, "name": "DMD2 SDXL 4-Step"},
    ]))
    (models / "custom.json").write_text(json.dumps([
        {"file": "m_f16.ckpt", "version": SDXL, "name": "M"},
        {"file": "a_f16.ckpt", "version": ANIMA, "name": "A"},
    ]))
    (cat / "models.json").write_text(json.dumps([]))
    for f in (ELAINA, INK, HIFUMI, DMD2, FIXED, "m_f16.ckpt", "a_f16.ckpt"):
        (models / f).write_bytes(b"")
    monkeypatch.setattr(loras, "CATALOGUE", cat)
    return models


def test_only_what_is_on_disk_is_listed_and_speed_loras_are_marked(dt):
    got = {l["file"]: l for l in loras.installed([str(dt)])}
    assert set(got) == {ELAINA, INK, HIFUMI, DMD2, FIXED}
    assert got[DMD2]["accelerator"] and not got[ELAINA]["accelerator"]
    # Draw Things' own weight range and trigger prefix, where it has them
    assert (got[INK]["weight"], got[INK]["weight_min"], got[INK]["weight_max"]) == (0.8, 0, 1.5)
    assert got[INK]["prefix"] == "inkstyle"
    assert (got[ELAINA]["weight_min"], got[ELAINA]["weight_max"]) == (-1.5, 2.5)


def test_another_quantisation_of_the_lora_is_still_it(dt):
    (dt / ELAINA).unlink()
    (dt / "elaina_lora_q8p.ckpt").write_bytes(b"")
    assert "elaina_lora_q8p.ckpt" in {l["file"] for l in loras.installed([str(dt)])}


def test_a_models_architecture_is_draw_things_own_record(dt):
    assert loras.model_version("m_f16.ckpt", [str(dt)]) == SDXL
    assert loras.model_version("m_q8p.ckpt", [str(dt)]) == SDXL   # any quantisation
    assert loras.model_version("nobody.ckpt", [str(dt)]) is None


def test_a_model_newer_than_the_catalogue_is_found_in_its_configs(dt):
    (dt.parent / "net" / "configs.json").write_text(json.dumps([
        {"name": "New SFT", "version": "new_arch",
         "configuration": {"model": "new_sft_q8p.ckpt", "steps": 30}},
        {"name": "no model", "version": "x", "configuration": {}},
    ]))
    assert loras.model_version("new_sft_i8x.ckpt", [str(dt)]) == "new_arch"
    # custom.json and the catalogue still come first
    assert loras.model_version("m_f16.ckpt", [str(dt)]) == SDXL


def test_only_a_lora_of_the_models_architecture_fits(dt):
    rows = {l["file"]: loras.describe(l, None, SDXL, {FIXED})
            for l in loras.installed([str(dt)])}
    assert rows[ELAINA]["fits"] and rows[INK]["fits"]
    assert not rows[HIFUMI]["fits"] and "Anima" in rows[HIFUMI]["why_not"]
    assert not rows[DMD2]["fits"] and rows[DMD2]["accelerator"]
    # a model's own fixed LoRA is not offered a second time
    assert not rows[FIXED]["fits"] and rows[FIXED]["accelerator"]
    # an unknown architecture is not guessed at
    assert not loras.describe(rows[ELAINA] | {"version": SDXL, "accelerator": False,
                                              "prefix": "", "name": "E"},
                              None, None, set())["fits"]


def dt_ckpt(path, tensors: bool):
    """A .ckpt as Draw Things leaves it: converted (a `tensors` table with
    rows), or an import that failed (an empty database)."""
    con = sqlite3.connect(path)
    if tensors:
        con.execute("CREATE TABLE tensors (name TEXT, type INTEGER, format INTEGER, "
                    "datatype INTEGER, dim BLOB, data BLOB)")
        con.execute("INSERT INTO tensors (name, data) VALUES ('w', x'00')")
    else:
        # a header and no tables, as Draw Things leaves it: SQLite writes
        # nothing at all for a database nobody stored anything in
        con.execute("CREATE TABLE t (x)")
        con.execute("DROP TABLE t")
    con.commit()
    con.close()


def test_a_failed_import_is_listed_but_not_offered(dt):
    (dt / ELAINA).unlink()
    dt_ckpt(dt / ELAINA, tensors=False)
    (dt / INK).unlink()
    dt_ckpt(dt / INK, tensors=True)
    got = {l["file"]: l for l in loras.installed([str(dt)])}
    assert got[ELAINA]["empty"] and not got[INK]["empty"]
    # a file that is not a database at all is not this failure
    assert not got[HIFUMI]["empty"]
    rows = {f: loras.describe(l, {"source": "match"}, SDXL, set()) for f, l in got.items()}
    assert not rows[ELAINA]["fits"] and "holds no weights" in rows[ELAINA]["why_not"]
    assert rows[INK]["fits"]


def test_draw_things_prefix_counts_as_a_trigger_word(dt):
    ink = next(l for l in loras.installed([str(dt)]) if l["file"] == INK)
    row = loras.describe(ink, {"source": "match", "trigger_words": ["ink lines"]}, SDXL, set())
    assert row["trigger_words"] == ["inkstyle", "ink lines"]


# -- who it is: Civitai ----------------------------------------------------------


def civitai_model(mid, name, tags, versions):
    return {"id": mid, "name": name, "tags": tags, "modelVersions": [
        {"id": vid, "name": vname, "baseModel": base, "trainedWords": words,
         "files": [{"name": fname}]}
        for vid, vname, base, words, fname in versions]}


ELAINA_LORA = {"file": ELAINA, "name": "Elaina", "version": SDXL}


def test_the_lora_is_the_one_version_of_its_architecture_with_its_file_name():
    results = [
        # same download name, SD 1.5: not this file, whatever it is called
        civitai_model(1, "Elaina (Majo no Tabitabi) LORA", ["character"],
                      [(10, "v2", "SD 1.5", ["elaina_sd15"], "Elaina.safetensors")]),
        civitai_model(2, "Pony XL - Elaina イレイナ - majo no tabitabi", ["character", "anime"],
                      [(20, "v1", "Illustrious", ["3l4in4ch4n", "witch hat"], "elaina.safetensors")]),
    ]
    got = loras.identify_auto(ELAINA_LORA, search=lambda q, bases=None: results)
    assert got["source"] == "match"
    assert (got["civitai_version_id"], got["kind"], got["title"]) == (20, "character", "Elaina イレイナ")
    assert got["trigger_words"] == ["3l4in4ch4n", "witch hat"]
    assert got["base_model"] == "Illustrious"


def test_two_versions_with_its_file_name_are_a_guess_not_an_answer():
    results = [
        civitai_model(2, "Elaina A", ["character"], [(20, "v1", "Illustrious", ["a"], "elaina.safetensors")]),
        civitai_model(3, "Elaina B", ["character"], [(30, "v1", "Pony", ["b"], "Elaina.safetensors")]),
    ]
    got = loras.identify_auto(ELAINA_LORA, search=lambda q, bases=None: results)
    assert got["source"] == "none"
    assert [c["civitai_version_id"] for c in got["candidates"]] == [20, 30]


def test_no_file_match_offers_the_architectures_results_as_candidates():
    results = [civitai_model(4, "Ajitani Hifumi — Blue Archive", ["character"],
                             [(40, "v1.0 Anima", "Anima", ["hifumi \\(blue archive\\)"], "hifumi_ba.safetensors")]),
               civitai_model(5, "Hifumi SD", ["character"], [(50, "v1", "SD 1.5", [], "x.safetensors")])]
    lora = {"file": HIFUMI, "name": "Hifumi_anima_v3", "version": ANIMA}
    got = loras.identify_auto(lora, search=lambda q, bases=None: results)
    assert got["source"] == "none"
    assert [c["civitai_version_id"] for c in got["candidates"]] == [40]
    assert got["candidates"][0]["title"] == "Ajitani Hifumi"


def test_an_architecture_civitai_has_no_name_for_is_not_searched():
    def search(q, bases=None):
        raise AssertionError("searched")
    assert loras.identify_auto({"file": "x.ckpt", "name": "x", "version": "ltx2"}, search=search)["source"] == "none"


def test_a_failed_search_is_not_an_answer():
    def search(q, bases=None):
        raise OSError("offline")
    with pytest.raises(OSError):
        loras.identify_auto(ELAINA_LORA, search=search)


def test_a_model_page_means_the_newest_version_for_this_architecture():
    page = {"modelVersions": [{"id": 3, "baseModel": "Anima"}, {"id": 2, "baseModel": "Illustrious"},
                              {"id": 1, "baseModel": "Illustrious"}]}
    get = lambda url: page
    assert loras.version_from_page("https://civitai.com/models/77/elaina", SDXL, get) == 2
    assert loras.version_from_page("https://civitai.com/models/77/elaina", ANIMA, get) == 3
    # an address that names a version is not a page, and nothing is asked
    assert loras.version_from_page("https://civitai.com/models/77?modelVersionId=9", SDXL,
                                   lambda u: 1 / 0) is None
    assert loras.version_from_page("3426860", SDXL, lambda u: 1 / 0) is None


@pytest.mark.parametrize("name,want", [
    ("Elaina (Majo no Tabitabi) LORA", "Elaina (Majo no Tabitabi)"),
    ("Pony XL - Elaina イレイナ - majo no tabitabi", "Elaina イレイナ"),
    ("Elaina [4 outfits] | Illustrious | Majo no Tabitabi", "Elaina [4 outfits]"),
    ("Daubrez Style - KREA", "Daubrez Style"),
    ("Mairimashita İruma-kun Art Style [AutismMix SDXL]", "Mairimashita İruma-kun Art Style"),
    ("akipeko style", "akipeko style"),
    ("[6in1] Ajitani Hifumi, | Blue Archive (阿慈谷ヒフミ)", "Ajitani Hifumi"),
    ("[PonyV6 XL] Azazel Ameri | Welcome to Demon School", "Azazel Ameri"),
])
def test_display_name_drops_what_only_says_the_base(name, want):
    assert loras.display_name(name) == want


@pytest.mark.parametrize("tags,want", [
    (["girl", "character", "anime"], "character"),
    (["style", "anime"], "style"),
    (["anime character", "style"], "character"),
    (["clothing"], "concept"),
    (["anime"], None),
])
def test_kind_from_tags(tags, want):
    assert loras.kind_of(tags) == want


def test_identities_are_kept_and_forgotten(tmp_path):
    ids = loras.Identities(tmp_path)
    assert ids.all() == {}
    ids.put(ELAINA, {"source": "none"})
    ids.put(INK, {"source": "user", "civitai_version_id": 5})
    assert loras.Identities(tmp_path).get(INK)["civitai_version_id"] == 5
    ids.put(ELAINA, None)
    assert set(ids.all()) == {INK}


@pytest.mark.parametrize("prompt,words,opener,want", [
    ("masterpiece, best quality, 1girl, smiling", ["3l4in4ch4n"], "masterpiece, best quality",
     "masterpiece, best quality, 3l4in4ch4n, 1girl, smiling"),
    ("A woman in a field.", ["elaina, witch hat"], "", "elaina, witch hat, A woman in a field."),
    # already there, in any case: not twice
    ("masterpiece, 3L4IN4CH4N, 1girl", ["3l4in4ch4n"], "masterpiece", "masterpiece, 3L4IN4CH4N, 1girl"),
    ("1girl", ["a", "a", " ", "b,"], "", "a, b, 1girl"),
    ("1girl", [], "", "1girl"),
])
def test_trigger_words_go_after_the_opener_once(prompt, words, opener, want):
    assert loras.add_words(prompt, words, opener) == want


# -- the passes ------------------------------------------------------------------


def m_spec(key="m", dt_filename="m_f16.ckpt") -> ModelSpec:
    return ModelSpec(
        key=key, label=key.upper(), dt_filename=dt_filename, cfg=5.0, sampler="Euler a",
        uses_negative_prompt=True, prompt_style="tags", quality_prefix="masterpiece",
        draft=StageSpec(size=768, steps=14),
        final=StageSpec(size=1536, steps=20, strength=0.5,
                        loras=[LoraSpec(file=FIXED, weight=0.5)]),
        upscale=StageSpec(size=2048, steps=16),
    )


@pytest.fixture
def client(tmp_path, monkeypatch, dt):
    reg = load_registry(CONFIG_PATH)
    reg.models = {"m": m_spec(), "a": m_spec("a", "a_f16.ckpt")}
    for spec in reg.models.values():
        for stage in (spec.draft, spec.final, spec.upscale):
            stage.default_steps = stage.steps
    reg.draw_things.models_dirs = [str(dt)]
    reg.draw_things.upscalers = ["up.ckpt"]
    (dt / "up.ckpt").write_bytes(b"")
    reg.apply_lora_choices({})
    reg.resolve_installed()
    monkeypatch.setattr(main, "registry", reg)
    monkeypatch.setattr(main, "store", Store(tmp_path / "data"))
    monkeypatch.setattr(main, "settings_store", SettingsStore(tmp_path / "data"))
    monkeypatch.setattr(main, "lora_identities", loras.Identities(tmp_path / "data"))
    main.lora_identities.put(ELAINA, {
        "source": "match", "civitai_version_id": 20, "civitai_model_id": 2,
        "title": "Elaina", "kind": "character", "trigger_words": ["3l4in4ch4n"]})
    # nothing in a test asks Civitai
    monkeypatch.setattr(loras, "civitai_search", lambda q: [])
    monkeypatch.setattr(loras, "identify_auto", lambda lora, search=None: {"source": "none", "candidates": []})
    monkeypatch.setattr(loras, "civitai_version", lambda vid: ({}, {}))
    monkeypatch.setattr(main, "job_queue", type("Q", (), {"put_nowait": lambda self, x: None})())
    with TestClient(main.app) as c:
        yield c


def done(client, kind="draft", **kw):
    sid = main.store.create_session("x").id
    gen = main.store.create_generation(
        session_id=sid, kind=kind, model_key=kw.pop("model_key", "m"),
        prompt=kw.pop("prompt", "masterpiece, 1girl, smiling"), negative_prompt="bad",
        seed=7, width=kw.pop("width", 768), height=kw.pop("height", 768), steps=14, cfg=5.0,
        sampler=None, loras=kw.pop("loras", []), **kw)
    main.store.set_status(gen.id, "done", None)
    return gen


def test_the_dialog_lists_what_fits_and_says_why_the_rest_does_not(client):
    body = client.get("/api/loras", params={"model_key": "m"}).json()
    rows = {r["file"]: r for r in body["loras"]}
    assert {f for f, r in rows.items() if r["fits"]} == {ELAINA, INK}
    assert rows[ELAINA]["title"] == "Elaina" and rows[ELAINA]["kind"] == "character"
    assert rows[ELAINA]["trigger_words"] == ["3l4in4ch4n"]
    assert rows[HIFUMI]["why_not"].startswith("made for Anima")
    # looked up once, the answer kept: INK had none, so it was asked
    assert main.lora_identities.get(INK) == {"source": "none", "candidates": []}
    assert main.lora_identities.get(HIFUMI) is None          # does not fit: never asked
    models = {m["key"]: m for m in client.get("/api/models").json()}
    assert (models["m"]["lora_picks"], models["a"]["lora_picks"]) == (2, 1)


def test_a_faithful_records_the_picks_and_puts_their_words_in_the_prompt(client):
    draft = done(client)
    r = client.post(f"/api/generations/{draft.id}/finalize", json={
        "mode": "faithful", "loras": [{"file": ELAINA, "weight": 0.8, "words": "3l4in4ch4n"}]})
    assert r.status_code == 200, r.text
    gen = main.store.get_generation(r.json()["id"])
    assert gen.prompt == "masterpiece, 3l4in4ch4n, 1girl, smiling"
    stage, picked = gen.loras
    assert (stage.file, stage.added) == (FIXED, False)
    assert (picked.file, picked.weight, picked.added) == (ELAINA, 0.8, True)
    assert (picked.label, picked.words, picked.civitai_version_id) == ("Elaina", "3l4in4ch4n", 20)


@pytest.mark.parametrize("pick,why", [
    ({"file": HIFUMI}, "made for Anima"),
    ({"file": DMD2}, "speed LoRA"),
    ({"file": FIXED}, "model's own settings"),
    ({"file": "nope.ckpt"}, "not a LoRA installed"),
    ({"file": INK, "weight": 2.0}, "outside 0 to 1.5"),
])
def test_a_pick_that_cannot_run_is_refused_with_the_reason(client, pick, why):
    draft = done(client)
    r = client.post(f"/api/generations/{draft.id}/finalize", json={"mode": "regen", "loras": [pick]})
    assert r.status_code == 400 and why in r.json()["detail"], r.text


def test_a_failed_import_cannot_be_picked(client, dt):
    (dt / ELAINA).unlink()
    dt_ckpt(dt / ELAINA, tensors=False)
    draft = done(client)
    r = client.post(f"/api/generations/{draft.id}/finalize", json={"mode": "regen",
                                                                   "loras": [{"file": ELAINA}]})
    assert r.status_code == 400 and "holds no weights" in r.json()["detail"], r.text


def test_the_same_lora_twice_is_refused(client):
    draft = done(client)
    r = client.post(f"/api/generations/{draft.id}/finalize",
                    json={"loras": [{"file": INK}, {"file": INK, "weight": 0.5}]})
    assert r.status_code == 400 and "twice" in r.json()["detail"]


def picked_final(client):
    draft = done(client)
    r = client.post(f"/api/generations/{draft.id}/finalize", json={
        "mode": "regen", "loras": [{"file": ELAINA, "weight": 0.7, "words": "3l4in4ch4n"}]})
    main.store.set_status(r.json()["id"], "done", None)
    return main.store.get_generation(r.json()["id"])


def test_upscale_and_fix_faces_keep_the_pictures_loras(client):
    final = picked_final(client)
    up = client.post(f"/api/generations/{final.id}/upscale", json={"size": 2048}).json()
    assert [(l["file"], l["weight"], l["added"]) for l in up["loras"]] == [(ELAINA, 0.7, True)]
    # its words came with the prompt, and are not added a second time
    assert up["prompt"].count("3l4in4ch4n") == 1
    face = client.post(f"/api/generations/{final.id}/detail", json={"box": [10, 10, 200, 200]}).json()
    assert [l["file"] for l in face["loras"]] == [FIXED, ELAINA]


def test_the_dialog_can_change_or_drop_them_for_the_upscale(client):
    final = picked_final(client)
    up = client.post(f"/api/generations/{final.id}/upscale",
                     json={"size": 2048, "loras": [{"file": INK, "weight": 0.5, "words": "inkstyle"}]}).json()
    assert [(l["file"], l["weight"]) for l in up["loras"]] == [(INK, 0.5)]
    assert up["prompt"].startswith("masterpiece, inkstyle, ")
    bare = client.post(f"/api/generations/{final.id}/upscale", json={"size": 2048, "loras": []}).json()
    assert bare["loras"] == []


def test_a_stand_in_of_another_architecture_drops_them_rather_than_failing(client):
    final = picked_final(client)
    up = client.post(f"/api/generations/{final.id}/upscale", json={"size": 2048, "via": "a"})
    assert up.status_code == 200, up.text
    assert up.json()["loras"] == []


def test_a_repaint_keeps_them_where_they_fit(client):
    final = picked_final(client)
    r = client.post(f"/api/generations/{final.id}/edit",
                    json={"prompt": "red dress", "box": [0, 0, 100, 100], "strength": 0.7}).json()
    assert [l["file"] for l in r["loras"]] == [FIXED, ELAINA]
    r = client.post(f"/api/generations/{final.id}/edit",
                    json={"prompt": "red dress", "box": [0, 0, 100, 100], "strength": 0.7,
                          "model_key": "a"}).json()
    assert r["loras"] == [{"file": FIXED, "weight": 0.5, "civitai_version_id": None,
                           "added": False, "label": None, "words": None}]


async def test_finalize_plus_puts_the_trigger_words_back(client, monkeypatch):
    draft = done(client)
    gen = client.post(f"/api/generations/{draft.id}/finalize", json={
        "mode": "describe", "loras": [{"file": ELAINA, "weight": 1.0, "words": "3l4in4ch4n"}]}).json()
    main.store.image_path(draft).parent.mkdir(parents=True, exist_ok=True)
    main.store.image_path(draft).write_bytes(b"png")

    async def up():
        return True

    async def has_vision():
        return True

    async def describe(*a, **kw):
        from app.schemas import PromptVariant
        return PromptVariant(prompt="masterpiece, 1girl, grey hair, witch hat", negative_prompt="bad")

    async def txt2img(**kw):
        raise RuntimeError("stop after the describe step")

    monkeypatch.setattr(main.dt, "is_up", up)
    monkeypatch.setattr(main.llm, "is_up", up)
    monkeypatch.setattr(main.llm, "has_vision", has_vision)
    monkeypatch.setattr(main.llm, "describe", describe)
    monkeypatch.setattr(main.dt, "txt2img", txt2img)
    await main.run_job(gen["id"])
    assert main.store.get_generation(gen["id"]).prompt == \
        "masterpiece, 3l4in4ch4n, 1girl, grey hair, witch hat"


def test_identify_by_hand(client, monkeypatch):
    seen = {}

    def facts(version_id):
        seen["id"] = version_id
        return ({"id": 9, "name": "Ink Style | Illustrious", "tags": ["style"]},
                {"id": version_id, "name": "v1", "baseModel": "Illustrious", "trainedWords": ["inky"]})

    monkeypatch.setattr(loras, "civitai_version", facts)
    monkeypatch.setattr(loras.identify_by_ref, "__defaults__", (facts,))
    r = client.post("/api/loras/identify", json={"file": INK, "ref": "urn:air:sdxl:lora:civitai:9@123"})
    assert r.status_code == 200, r.text
    assert seen["id"] == 123
    row = next(x for x in client.get("/api/loras", params={"model_key": "m"}).json()["loras"]
               if x["file"] == INK)
    assert (row["title"], row["kind"], row["identified"]) == ("Ink Style", "style", "user")
    assert row["trigger_words"] == ["inkstyle", "inky"]
    # forgotten on an empty ref
    assert client.post("/api/loras/identify", json={"file": INK, "ref": ""}).json()["identity"] is None
    assert client.post("/api/loras/identify", json={"file": "nope.ckpt", "ref": "1"}).status_code == 404
    assert client.post("/api/loras/identify", json={"file": INK, "ref": "what"}).status_code == 400


def test_a_published_picture_credits_a_lora_identified_after_it_was_made(client):
    draft = done(client)
    gen = done(client, kind="final", parent_id=draft.id,
               loras=[{"file": INK, "weight": 0.5, "added": True}])
    main.lora_identities.put(INK, {"source": "user", "civitai_version_id": 555})
    credited = main._loras_credited(gen, gen)
    assert [(l.file, l.civitai_version_id) for l in credited] == [(INK, 555)]


# -- the drafts: picked in the composer ------------------------------------------


def test_the_composers_picks_go_to_each_model_they_fit(client):
    sid = main.store.create_session("x").id
    r = client.post(f"/api/sessions/{sid}/drafts", json={
        "variants": [{"prompt": "1girl, smiling", "negative_prompt": ""}],
        "model_keys": ["m", "a"],
        "loras": [{"file": ELAINA, "weight": 0.9, "words": "3l4in4ch4n"},
                  {"file": HIFUMI, "weight": 1.0, "words": "hifumi \\(blue archive\\)"}]})
    assert r.status_code == 200, r.text
    by_model = {g["model_key"]: g for g in r.json()}
    sdxl, anima = by_model["m"], by_model["a"]
    # each model takes the one made for it, with its words, and not the other's
    assert [l["file"] for l in sdxl["loras"] if l["added"]] == [ELAINA]
    assert sdxl["prompt"] == "masterpiece, 3l4in4ch4n, 1girl, smiling"
    assert [l["file"] for l in anima["loras"] if l["added"]] == [HIFUMI]
    assert "3l4in4ch4n" not in anima["prompt"] and "hifumi" in anima["prompt"]


def test_a_composer_pick_that_is_not_installed_is_still_refused(client):
    sid = main.store.create_session("x").id
    r = client.post(f"/api/sessions/{sid}/drafts", json={
        "variants": [{"prompt": "1girl", "negative_prompt": ""}], "model_keys": ["m"],
        "loras": [{"file": "nope.ckpt"}]})
    assert r.status_code == 400 and "not a LoRA installed" in r.json()["detail"]


def test_the_chain_from_a_lora_draft_keeps_it_without_being_asked(client):
    sid = main.store.create_session("x").id
    draft = client.post(f"/api/sessions/{sid}/drafts", json={
        "variants": [{"prompt": "1girl", "negative_prompt": ""}], "model_keys": ["m"],
        "loras": [{"file": ELAINA, "weight": 0.9, "words": "3l4in4ch4n"}]}).json()[0]
    main.store.set_status(draft["id"], "done", None)
    f = client.post(f"/api/generations/{draft['id']}/finalize", json={"mode": "faithful"}).json()
    assert [(l["file"], l["weight"]) for l in f["loras"] if l["added"]] == [(ELAINA, 0.9)]
    assert f["prompt"].count("3l4in4ch4n") == 1
    more = client.post(f"/api/generations/{draft['id']}/more", json={"count": 1}).json()[0]
    assert [l["file"] for l in more["loras"] if l["added"]] == [ELAINA]
    assert more["prompt"].count("3l4in4ch4n") == 1
    # Amend's drafts too, and an explicit empty set from the card means none
    amend = client.post(f"/api/sessions/{sid}/drafts", json={
        "variants": [{"prompt": "masterpiece, 3l4in4ch4n, 1girl, red dress", "negative_prompt": ""}],
        "model_keys": ["m"], "parent_id": draft["id"]}).json()[0]
    assert [l["file"] for l in amend["loras"] if l["added"]] == [ELAINA]
    bare = client.post(f"/api/generations/{draft['id']}/finalize", json={"mode": "regen", "loras": []}).json()
    assert not [l for l in bare["loras"] if l["added"]]


def test_the_composers_dialog_lists_for_every_selected_model(client):
    body = client.get("/api/loras", params=[("model_key", "m"), ("model_key", "a")]).json()
    rows = {r["file"]: r for r in body["loras"]}
    assert rows[ELAINA]["fits_models"] == ["m"] and rows[HIFUMI]["fits_models"] == ["a"]
    assert rows[HIFUMI]["fits"] and rows[HIFUMI]["why_not"] is None
    assert not rows[DMD2]["fits"]
    assert [m["key"] for m in body["models"]] == ["m", "a"]
    assert client.get("/api/loras", params={"model_key": "nobody"}).status_code == 404


def test_a_2x_fast_picture_keeps_the_record_so_its_upscale_keeps_the_loras(client, monkeypatch):
    final = picked_final(client)
    monkeypatch.setattr(main.esrgan, "available", lambda: True)
    # the 2x picture is 3072: only a tiled model takes it further
    monkeypatch.setattr(main.registry.models["m"], "tiled_diffusion", True)

    async def run(gen):
        main.store.set_status(gen.id, "done", None)

    monkeypatch.setattr(main, "run_esrgan_job", run)
    fast = client.post(f"/api/generations/{final.id}/esrgan", json={"flavor": "anime"})
    assert fast.status_code == 200, fast.text
    assert [l["file"] for l in fast.json()["loras"]] == [FIXED, ELAINA]
    up = client.post(f"/api/generations/{fast.json()['id']}/upscale", json={"size": 4096})
    assert up.status_code == 200, up.text
    assert [l["file"] for l in up.json()["loras"] if l["added"]] == [ELAINA]


@pytest.mark.parametrize("name,want", [
    # Civitai's search wants words: the run-together form found nothing
    ("MairimashitaIruma-Kun_AzazelAmeri_IlluXL", ["MairimashitaIruma-Kun_AzazelAmeri_IlluXL",
      "Mairimashita Iruma Kun Azazel Ameri IlluXL", "Mairimashita Iruma Kun Azazel Ameri"]),
    ("Hifumi_anima_v3", ["Hifumi_anima_v3", "Hifumi anima v3", "Hifumi"]),
    # an acronym is not split into two words
    ("minpeter/LoRA-FLUX-anime-style-v2", ["minpeter/LoRA-FLUX-anime-style-v2",
      "minpeter LoRA FLUX anime style v2", "minpeter anime"]),
])
def test_queries_are_words(name, want):
    assert loras._queries({"file": "x_lora_f16.ckpt", "name": name}) == want


def test_the_search_asks_only_for_the_loras_bases():
    asked = []
    loras.identify_auto({"file": HIFUMI, "name": "Hifumi_anima_v3", "version": ANIMA},
                        search=lambda q, bases=None: asked.append(bases) or [])
    assert asked and all(b == ["Anima"] for b in asked)


def test_a_not_found_from_an_older_search_is_asked_again():
    assert not loras.looked_up(None)
    assert not loras.looked_up({"source": "none"})                     # before versions
    assert loras.looked_up({"source": "none", "search": loras.SEARCH_VERSION})
    # a match or the user's answer is never asked again, however old
    assert loras.looked_up({"source": "match"}) and loras.looked_up({"source": "user"})


def test_a_pasted_page_gives_the_version_that_is_this_file():
    page = {"modelVersions": [
        {"id": 3, "baseModel": "Illustrious", "files": [{"name": "other.safetensors"}]},
        {"id": 2, "baseModel": "Illustrious", "files": [{"name": "Elaina.safetensors"}]}]}
    assert loras.version_from_page("https://civitai.com/models/77/x", SDXL, lambda u: page,
                                   file=ELAINA) == 2


def test_a_page_with_no_version_for_this_base_is_refused():
    """The reported case: the Ameri page to hand was the creator's SD 1.5 LoRA."""
    page = {"modelVersions": [{"id": 257746, "baseModel": "SD 1.5",
                               "files": [{"name": "MairimashitaIrumaKun_AzazelAmeri.safetensors"}]}]}
    with pytest.raises(ValueError, match="only SD 1.5 versions"):
        loras.version_from_page("https://civitai.com/models/228403/azazel-ameri", SDXL,
                                lambda u: page, file="mairimashitairuma_kun_azazelameri_illuxl_lora_f16.ckpt")


def test_a_version_for_another_base_is_refused(client, monkeypatch):
    facts = lambda vid: ({"id": 1, "name": "Ink SD", "tags": ["style"]},
                         {"id": vid, "name": "v1", "baseModel": "SD 1.5", "trainedWords": []})
    monkeypatch.setattr(loras.identify_by_ref, "__defaults__", (facts,))
    r = client.post("/api/loras/identify", json={"file": INK, "ref": "123"})
    assert r.status_code == 400 and "for SD 1.5" in r.json()["detail"], r.text
    assert main.lora_identities.get(INK) is None


def test_a_kept_answer_is_shown_under_todays_name_rules(dt):
    hifumi = next(l for l in loras.installed([str(dt)]) if l["file"] == HIFUMI)
    kept = {"source": "match", "model": "[6in1] Ajitani Hifumi, | Blue Archive",
            "title": "[6in1] Ajitani Hifumi"}
    assert loras.describe(hifumi, kept, ANIMA, set())["title"] == "Ajitani Hifumi"


# -- the author's strength ------------------------------------------------------

def example(*resources, prompt=""):
    return {"meta": {"prompt": prompt, "resources": [
        {"type": "lora", "name": n, "weight": w} for n, w in resources]}}


def test_the_examples_weight_is_this_loras_among_the_stacked_ones():
    version = {"files": [{"name": "Hifumi_anima_v3.safetensors"}], "images": [
        example(("Hifumi_anima_v3", 1), ("BlueArchiveStyleB1", 0.6)),
        example(("Hifumi_anima_v3", 0.8), ("Hifumi_anima_v3", 0.3)),   # one per picture
        example(prompt="1girl, <lora:Hifumi_anima_v3:0.7>, <lora:other:0.2>"),
        example(("Hifumi_anima_v3", None)),            # no data, no weight
        {"meta": None}, {},
    ]}
    assert loras.sample_weights(version) == [1.0, 0.8, 0.7]


def test_the_typical_weight_is_the_median_on_the_sliders_steps():
    assert loras.typical_weight([]) is None
    assert loras.typical_weight([0.9] * 6) == 0.9
    assert loras.typical_weight([0.6, 1.0, 0.7]) == 0.7
    assert loras.typical_weight([0.6, 0.73]) == 0.65


def test_the_descriptions_weight_sentences_are_kept_as_written():
    model = ("<p>Portrait style.</p><p>Trigger words: mythp0rt</p><p>Works on: 0.6-1 weights</p>"
             "<p>Anime style.</p><p>Works on: 0.6-1 weights.</p>"
             "<p>Hires fix: denoising strength 0.4</p><p>Lower the weight if it is too strong.</p>"
             "<p>Trained 12 epochs, network dim 32, weight decay 0.1</p>")
    assert loras.weight_notes(None, model) == ["Works on: 0.6-1 weights"]
    bilingual = ("<p>建议从 LoRA 强度 1.0 开始，再根据实际效果调整。</p>"
                 "<p>Start with a LoRA weight of <strong>1.0</strong> , then adjust to taste.</p>")
    assert loras.weight_notes(bilingual) == ["Start with a LoRA weight of 1.0, then adjust to taste."]
    assert loras.weight_notes("<p>建议从 LoRA 强度 1.0 开始</p>") == ["建议从 LoRA 强度 1.0 开始"]
    assert loras.weight_notes("", None) == []


def test_the_authors_weight_starts_the_slider_only_where_draw_things_has_none(dt):
    by_file = {l["file"]: l for l in loras.installed([str(dt)])}
    adv = {"source": "match", "civitai_version_id": 1, "model": "X",
           "advice": {"samples": [0.9, 0.9], "notes": ["use 0.8"]}}
    row = loras.describe(by_file[ELAINA], adv, SDXL, set())
    assert (row["weight"], row["author_weight"], row["author_samples"], row["author_range"],
            row["weight_notes"], row["advice_known"]) == (0.9, 0.9, 2, [0.9, 0.9], ["use 0.8"], True)
    # Ink's entry says 0.8: Draw Things' own value is the user's, and stands
    assert loras.describe(by_file[INK], adv, SDXL, set())["weight"] == 0.8
    plain = loras.describe(by_file[ELAINA], {**adv, "advice": None}, SDXL, set())
    assert (plain["weight"], plain["author_weight"], plain["advice_known"]) == (1.0, None, False)


def test_advice_is_fetched_once_and_a_vanished_version_has_none():
    calls = []

    def facts(vid):
        calls.append(vid)
        return ({"description": "<p>weight 0.7 works best</p>"},
                {"files": [{"name": "Ink.safetensors"}], "images": [example(("Ink", 0.7))]})

    ident = {"source": "match", "civitai_version_id": 5}
    got = loras.with_advice(ident, facts)
    assert got["advice"] == {"samples": [0.7], "notes": ["weight 0.7 works best"]}
    assert loras.with_advice(got, facts) is got and calls == [5]
    # nothing to ask about an unidentified one
    none = {"source": "none", "candidates": []}
    assert loras.with_advice(none, facts) is none and calls == [5]

    def gone(vid):
        raise loras.urllib.error.HTTPError("u", 404, "Not Found", {}, None)

    assert loras.with_advice(ident, gone)["advice"] == {"samples": [], "notes": []}

    def down(vid):
        raise loras.urllib.error.HTTPError("u", 503, "Unavailable", {}, None)

    with pytest.raises(loras.urllib.error.HTTPError):
        loras.with_advice(ident, down)


def test_an_answer_kept_before_advice_gets_it_on_the_next_listing(client, monkeypatch):
    def facts(vid):
        return ({"description": ""}, {"files": [{"name": "Elaina.safetensors"}],
                                      "images": [example(("Elaina", 0.9))] * 3})

    monkeypatch.setattr(loras, "civitai_version", facts)
    row = next(x for x in client.get("/api/loras", params={"model_key": "m"}).json()["loras"]
               if x["file"] == ELAINA)
    assert (row["weight"], row["author_weight"], row["author_samples"]) == (0.9, 0.9, 3)
    assert main.lora_identities.get(ELAINA)["trigger_words"] == ["3l4in4ch4n"]   # the rest kept
    assert main.lora_identities.get(ELAINA)["advice"]["samples"] == [0.9] * 3


def test_civitai_failing_on_the_advice_keeps_the_answer_and_asks_again(client, monkeypatch):
    asked = []

    def down(vid):
        asked.append(vid)
        raise OSError("offline")

    monkeypatch.setattr(loras, "civitai_version", down)
    for _ in range(2):
        row = next(x for x in client.get("/api/loras", params={"model_key": "m"}).json()["loras"]
                   if x["file"] == ELAINA)
        assert (row["identified"], row["advice_known"], row["weight"]) == ("match", False, 1.0)
    assert asked == [20, 20]


def test_a_version_named_by_hand_brings_its_advice(client, monkeypatch):
    facts = lambda vid: ({"id": 9, "name": "Hifumi", "tags": ["character"], "description": ""},
                         {"id": vid, "name": "v3", "baseModel": "Illustrious", "trainedWords": [],
                          "files": [{"name": "Elaina.safetensors"}],
                          "images": [example(("Elaina", 0.75))]})
    monkeypatch.setattr(loras.identify_by_ref, "__defaults__", (facts,))
    assert client.post("/api/loras/identify", json={"file": ELAINA, "ref": "77"}).status_code == 200
    row = next(x for x in client.get("/api/loras", params={"model_key": "m"}).json()["loras"]
               if x["file"] == ELAINA)
    assert (row["author_weight"], row["weight"]) == (0.75, 0.75)


# -- Restyle: a LoRA on a finished picture, at its own size ------------------------

def test_restyle_redraws_the_picture_at_its_size_with_the_picked_loras(client):
    final = picked_final(client)
    r = client.post(f"/api/generations/{final.id}/edit", json={
        "prompt": "", "strength": 0.45, "steps": 44, "full_size": True,
        "loras": [{"file": INK, "weight": 0.8, "words": "inkstyle"}]})
    assert r.status_code == 200, r.text
    gen = r.json()
    assert (gen["kind"], gen["width"], gen["height"], gen["strength"], gen["steps"]) == \
        ("edit", final.width, final.height, 0.45, 44)
    # the picks replace the picture's own: Elaina unticked is Elaina gone
    assert [(l["file"], l["weight"], l["added"]) for l in gen["loras"]] == [
        (FIXED, 0.5, False), (INK, 0.8, True)]
    # the picture's own prompt, with the new LoRA's words after the opener
    assert gen["prompt"] == "masterpiece, inkstyle, 3l4in4ch4n, 1girl, smiling"


def test_restyle_at_the_finals_size_runs_the_finals_steps_in_full(client):
    final = picked_final(client)
    gen = client.post(f"/api/generations/{final.id}/edit", json={
        "prompt": "", "strength": 0.4, "full_size": True, "loras": []}).json()
    # img2img runs steps x strength of them: 50 x 0.4 is the final's 20
    assert (gen["width"], gen["steps"]) == (final.width, 50)


def test_restyle_of_an_upscaled_picture_runs_on_the_upscales_schedule(client):
    """Not the final's steps in full at four times the pixels: that pass cost
    several upscales, which is what was reported as a slow LoRA."""
    final = picked_final(client)
    up = client.post(f"/api/generations/{final.id}/upscale", json={"size": 2048}).json()
    main.store.set_status(up["id"], "done", None)
    gen = client.post(f"/api/generations/{up['id']}/edit", json={
        "prompt": "", "strength": 0.5, "full_size": True,
        "loras": [{"file": INK, "weight": 0.8, "words": "inkstyle"}]}).json()
    spec = main.registry.models["m"]
    assert (gen["width"], gen["height"]) == (up["width"], up["height"])
    assert gen["steps"] == spec.upscale.steps < spec.final.steps / 0.5
    # the upscale stage's own LoRAs, not the final's fixed one
    assert [l["file"] for l in gen["loras"]] == [INK]
    # a plain whole-picture edit of it is not a Restyle and keeps the edit's steps
    plain = client.post(f"/api/generations/{up['id']}/edit", json={
        "prompt": "red hair", "strength": 0.5, "full_size": True}).json()
    assert plain["steps"] == spec.final.steps


def test_restyle_with_nothing_ticked_runs_without_them(client):
    final = picked_final(client)
    gen = client.post(f"/api/generations/{final.id}/edit", json={
        "prompt": "", "strength": 0.5, "loras": []}).json()
    assert [l["file"] for l in gen["loras"]] == [FIXED]


def test_restyle_of_an_instruction_edit_starts_from_the_drawn_prompt(client, monkeypatch):
    final = picked_final(client)
    editor = m_spec("ed").model_copy(update={"edit_only": True})
    monkeypatch.setitem(main.registry.models, "ed", editor)
    edited = done(client, kind="edit", model_key="ed", prompt="make her hair red", parent_id=final.id)
    gen = client.post(f"/api/generations/{edited.id}/edit", json={
        "prompt": "", "strength": 0.5, "model_key": "m",
        "loras": [{"file": ELAINA, "weight": 0.7, "words": "3l4in4ch4n"}]}).json()
    assert gen["prompt"] == final.prompt
    # and the editor itself takes no LoRAs
    r = client.post(f"/api/generations/{edited.id}/edit", json={
        "prompt": "", "strength": 1.0, "model_key": "ed", "loras": []})
    assert r.status_code == 400 and "no LoRAs" in r.text


def test_restyle_refuses_a_lora_that_cannot_run(client):
    final = picked_final(client)
    r = client.post(f"/api/generations/{final.id}/edit", json={
        "prompt": "", "strength": 0.5, "loras": [{"file": HIFUMI, "weight": 1, "words": ""}]})
    assert r.status_code == 400 and "made for" in r.text
