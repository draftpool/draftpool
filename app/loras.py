"""The style and character LoRAs installed in Draw Things, for the finishing passes.

Draw Things keeps its own list of every LoRA it has: the ones imported by hand
in Models/custom_lora.json, the ones downloaded from its catalogue in the
catalogue cache's loras.json. Each entry names the file and the architecture
it was trained for (`version`: "sdxl_base_v0.9", "cosmos2.5_2b", "krea_2"...),
and a checkpoint's entry in custom.json or the catalogue's models.json names
its architecture the same way. That pair is the whole compatibility check: a
LoRA loads on a model of its own architecture and on nothing else. It cannot
say whether an Illustrious character LoRA suits a photoreal SDXL merge --
both are "sdxl_base_v0.9" -- so the base model Civitai lists for the LoRA is
shown beside it, and that call is the user's.

What is listed is what a person picks for the look of a picture: speed LoRAs
(Lightning, Hyper, DMD2, Turbo and the like) are left out, because they come
with their own steps and cfg and are the settings dialog's ticks, never a
per-picture choice; so is any LoRA a model already runs with fixed.

Draw Things records nothing about what a LoRA *is*: its `prefix` (the trigger
words) was empty on every import seen, and there is no character/style field.
Civitai has both -- the model's tags say character or style, the version's
`trainedWords` are its trigger words -- but Draw Things' converted .ckpt does
not hash to the file Civitai serves, so the LoRA has to be found another way.
`identify_auto` searches Civitai for the LoRA's name and accepts a result only
when one of its version's files is the one imported (Draw Things names the
import after the download) *and* that version is for this architecture. Name
search alone is not enough: "Elaina" finds five LoRAs, two of them SD 1.5 ones
with the same download name as an SDXL one. Anything not matched that way
stays unidentified until the user gives its Civitai page (`identify_by_ref`).
Both answers are kept in DATA_DIR/loras.json, a lookup is never repeated, and
a network failure is not recorded as "not found".

How strongly to apply one is the author's call, and Civitai's public API has
no field for it (the site's own "recommended strength" is behind an endpoint
that refuses outside callers). Two things on the page say it anyway, and both
are kept with the answer (`advice`): the weight the author used on their own
example pictures, read from each picture's generation data, and any sentence
of the description that gives a weight in numbers. The first is a value and
becomes the slider's starting point when Draw Things records none; the second
is free text, so it is shown as written and never parsed into the slider.
"""

from __future__ import annotations

import html
import json
import logging
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from . import registry
from .registry import _stem, match_filename

log = logging.getLogger(__name__)

CATALOGUE = Path.home() / "Library/Containers/com.liuliu.draw-things/Data/Library/Caches/net"
IDENTITIES = "loras.json"
# Bumped when identify_auto finds more than it did: a "none" recorded by an
# older search is asked again, a match or the user's answer never is.
# 2: filtered to the LoRA's bases and split into words (Hifumi, Azazel Ameri).
SEARCH_VERSION = 2

# Draw Things' own bounds when an entry gives none
WEIGHT_MIN, WEIGHT_MAX, WEIGHT_DEFAULT = -1.5, 2.5, 1.0
# More than this many on one pass is not a picture anyone is choosing
MAX_ADDED = 6

# Accelerators: their recipe is a model setting (the ⚙ ticks), not a look.
# Matched on the file and the name Draw Things gives it.
_SPEED = re.compile(
    r"lightning|hyper|turbo|dmd2?|\blcm\b|_lcm|\btcd\b|_tcd|distill|\d+[-_ ]?steps?\b",
    re.IGNORECASE,
)

# Architectures as people say them, for "made for ..." beside an incompatible one
ARCH_LABELS = {
    "v1": "SD 1.5",
    "v2": "SD 2",
    "sdxl_base_v0.9": "SDXL (incl. Illustrious, Pony, NoobAI)",
    "sdxl_refiner_v0.9": "SDXL refiner",
    "sd3": "SD 3",
    "sd3_large": "SD 3.5 Large",
    "flux1": "FLUX.1",
    "flux2_9b": "FLUX.2 klein 9B",
    "flux2_4b": "FLUX.2 klein 4B",
    "flux3_5b": "FLUX.3 klein",
    "cosmos2.5_2b": "Anima (Cosmos 2B)",
    "krea_2": "Krea 2",
    "qwen_image": "Qwen Image",
    "qwen_image_2.1": "Qwen Image 2.1",
    "z_image": "Z-Image",
    "hidream_i1": "HiDream",
    "ideogram_4": "Ideogram 4",
    "minimax_h3": "MiniMax H3 (video)",
    "minimax_h3_image": "MiniMax H3 Image",
    "moss_image": "MOSS Image",
    "ltx2": "LTX-2 (video)",
    "ltx2.3": "LTX-2.3 (video)",
    "wan_v2.1_1.3b": "Wan 2.1 (video)",
    "wan_v2.1_14b": "Wan 2.1/2.2 (video)",
    "wan_v2.2_5b": "Wan 2.2 5B (video)",
    "hunyuan_video": "Hunyuan Video",
}

# Civitai's "Base Model" values that are each Draw Things architecture. Only
# what is here can be matched automatically: a version on another base is
# never taken for this file, however its download is named.
CIVITAI_BASES = {
    "v1": {"SD 1.5", "SD 1.5 LCM", "SD 1.5 Hyper"},
    "sdxl_base_v0.9": {"SDXL 1.0", "SDXL 0.9", "SDXL Lightning", "SDXL Hyper",
                       "SDXL Turbo", "Illustrious", "NoobAI", "Pony"},
    "flux1": {"Flux.1 D", "Flux.1 S", "Flux.1 Krea", "Flux.1 Kontext"},
    "flux2_9b": {"Flux.2 Klein 9B", "Flux.2 Klein 9B-base"},
    "flux2_4b": {"Flux.2 Klein 4B", "Flux.2 Klein 4B-base"},
    "cosmos2.5_2b": {"Anima"},
    "flux3_5b": {"Flux.3 Klein", "Flux.3 Klein-base"},
    "krea_2": {"Krea 2", "Krea 2 Turbo"},
    # Civitai files Qwen Image 2.1 LoRAs under "Qwen 2" too, so that base is
    # searched for both: a match still needs the file name to agree
    "qwen_image": {"Qwen", "Qwen 2"},
    "qwen_image_2.1": {"Qwen 2.1", "Qwen 2"},
    "minimax_h3_image": {"MiniMax H3 Image"},
    "moss_image": {"MOSS Image"},
    "z_image": {"ZImageTurbo", "ZImageBase"},
    "hidream_i1": {"HiDream"},
}

# Civitai tags that say what a LoRA is, in the order they decide it: a
# "character" LoRA tagged "anime style" too is still a character
_KINDS = (
    ("character", {"character", "characters", "anime character", "game character",
                   "celebrity", "real person", "person"}),
    ("style", {"style", "art style", "artstyle", "artist", "artist style", "styles"}),
    ("concept", {"concept", "clothing", "outfit", "poses", "pose", "background",
                 "objects", "object", "tool", "vehicle", "buildings"}),
)

# Segments of a Civitai model name that only say what it was trained on
_NAME_NOISE = re.compile(
    r"^(?:(?:pony|sdxl|sd ?1\.5|xl|illustrious|illu|il|noobai|noob|anima|flux(?:\.\d)?|"
    r"krea(?: ?2)?|qwen|lora|locon|lycoris|v\d+(?:\.\d+)*)\b[\s/+&,]*)+$",
    re.IGNORECASE,
)


_CACHE: dict[Path, tuple[float, Any]] = {}


def _read_json(path: Path) -> Any:
    """A JSON file, parsed once per change: /api/models asks for every model's
    architecture on each page load, and the catalogue is a few hundred KB."""
    try:
        mtime = path.stat().st_mtime
        hit = _CACHE.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    _CACHE[path] = (mtime, data)
    return data


def _first_in_dirs(dirs: list[str], name: str) -> list[dict]:
    """The list Draw Things keeps in `name`, from the first models folder that has one."""
    for d in dirs:
        data = _read_json(Path(d).expanduser() / name)
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict) and e.get("file")]
    return []


def model_version(dt_filename: str, dirs: list[str], catalogue: Optional[Path] = None) -> Optional[str]:
    """The architecture Draw Things records for this checkpoint, or None if it records none.

    custom.json for an import, the catalogue for a model Draw Things ships;
    matched on the stem, so another quantisation of the same model still
    answers. Last, configs.json, Draw Things' recommended settings: a model
    newer than the cached catalogue (MOSS Image) is named only there, as the
    `model` of a configuration with the architecture beside it.
    """
    want = _stem(dt_filename)
    catalogue = catalogue or CATALOGUE
    sources = [_first_in_dirs(dirs, "custom.json")]
    for name in ("models.json", "uncurated_models.json"):
        data = _read_json(catalogue / name)
        sources.append([e for e in data if isinstance(e, dict)] if isinstance(data, list) else [])
    configs = _read_json(catalogue / "configs.json")
    sources.append([{"file": (e.get("configuration") or {}).get("model"), "version": e.get("version")}
                    for e in configs if isinstance(e, dict)
                    and isinstance(e.get("configuration"), dict)] if isinstance(configs, list) else [])
    for entries in sources:
        for e in entries:
            if _stem(str(e.get("file") or "")) == want and e.get("version"):
                return e["version"]
    return None


def arch_label(version: Optional[str]) -> str:
    if not version:
        return "an architecture Draw Things does not record"
    return ARCH_LABELS.get(version, version)


def is_accelerator(entry: dict) -> bool:
    """A speed LoRA: the settings dialog's business, never a look to pick."""
    if entry.get("is_consistency_model"):
        return True
    return bool(_SPEED.search(entry.get("file", "")) or _SPEED.search(entry.get("name", "")))


_SQLITE = b"SQLite format 3\x00"
_HOLDS: dict[Path, tuple[tuple[float, int], bool]] = {}


def holds_weights(path: Optional[Path]) -> bool:
    """False for an import Draw Things gave up on: a database with no weights in it.

    A failed import can leave both the .ckpt and its custom_lora.json entry
    behind: an empty 4 KB SQLite file with no `tensors` table, listed for its
    architecture like any other (seen on a LoRA whose download was named
    ..._INT8). There is nothing in it to apply. Only a SQLite file is
    judged: anything else is not this failure, and is left to Draw Things.
    Read once per change of the file.
    """
    if path is None:
        return True
    try:
        st = path.stat()
        key = (st.st_mtime, st.st_size)
        hit = _HOLDS.get(path)
        if hit and hit[0] == key:
            return hit[1]
        with path.open("rb") as fh:
            is_db = fh.read(len(_SQLITE)) == _SQLITE
    except OSError:
        return True
    ok = True
    if is_db:
        try:
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                ok = con.execute("SELECT 1 FROM tensors LIMIT 1").fetchone() is not None
            finally:
                con.close()
        except sqlite3.Error:
            ok = False
    _HOLDS[path] = (key, ok)
    return ok


def _path_in(dirs: list[str], name: str) -> Optional[Path]:
    for d in dirs:
        p = Path(d).expanduser() / name
        if p.is_file():
            return p
    return None


def installed(dirs: list[str], catalogue: Optional[Path] = None, *,
              files: Optional[set[str]] = None) -> list[dict]:
    """Every LoRA on disk that Draw Things has an entry for, one per file.

    Each is {file, name, version, prefix, weight, weight_set, weight_min,
    weight_max, accelerator, empty}. An import's own entry wins over the catalogue's for the
    same file. A LoRA on disk with no entry anywhere has no architecture to
    check and is left out: Draw Things itself would not know what to load it
    on. One whose import failed (`empty`, see holds_weights) is kept, so
    the dialog can say why it is not on offer.
    """
    on_disk = registry.installed_files(dirs) if files is None else files
    catalogue_loras = _read_json((catalogue or CATALOGUE) / "loras.json")
    entries = _first_in_dirs(dirs, "custom_lora.json") + (
        [e for e in catalogue_loras if isinstance(e, dict) and e.get("file")]
        if isinstance(catalogue_loras, list) else [])
    out: dict[str, dict] = {}
    for e in entries:
        found = match_filename(e["file"], on_disk)
        if not found or found in out:
            continue
        w = e.get("weight") if isinstance(e.get("weight"), dict) else {}
        out[found] = {
            "file": found,
            "name": e.get("name") or found.removesuffix(".ckpt"),
            "version": e.get("version"),
            "prefix": (e.get("prefix") or "").strip(),
            "weight": float(w.get("value", WEIGHT_DEFAULT)),
            # Draw Things' own value, or only the fallback: the author's
            # example weight may take the place of the second, never the first
            "weight_set": "value" in w,
            "weight_min": float(w.get("lower_bound", WEIGHT_MIN)),
            "weight_max": float(w.get("upper_bound", WEIGHT_MAX)),
            "accelerator": is_accelerator(e),
            "empty": not holds_weights(_path_in(dirs, found)),
        }
    return sorted(out.values(), key=lambda l: l["name"].lower())


# -- what each LoRA is: Civitai, matched or given --------------------------------


def _norm(name: str) -> str:
    """A file name reduced to what an import and its download share.

    Draw Things lower-cases the download's name, turns its punctuation into
    underscores and appends "_lora_f16": "Hifumi_anima_v3.safetensors" is
    imported as "hifumi_anima_v3_lora_f16.ckpt". Both come out "hifumianimav3".
    """
    s = name.lower()
    s = re.sub(r"\.(safetensors|ckpt|pt|bin)$", "", s)
    s = re.sub(r"(_lora)?_(f16|f32|q8p|q6p|bf16)$", "", s)
    s = re.sub(r"_lora$", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def kind_of(tags: list[str]) -> Optional[str]:
    have = {t.lower().strip() for t in tags or []}
    for kind, words in _KINDS:
        if have & words:
            return kind
    return None


def display_name(model_name: str) -> str:
    """A Civitai model's name without the parts that only say what it runs on.

    "Pony XL - Elaina イレイナ - majo no tabitabi" is Elaina; "Elaina
    (Majo no Tabitabi) LORA" is "Elaina (Majo no Tabitabi)". The first
    segment that is not base-model noise, with "LoRA" taken off. The whole
    name is kept beside it for the tooltip.
    """
    # a leading tag ("[6in1]", "[REQUEST]", "[PonyV6 XL]") says what the upload
    # is, not who: it goes, where "[4 outfits]" after the name stays
    name = re.sub(r"^(?:\s*[\[【][^\]】]*[\]】])+\s*", "", model_name or "")
    parts = [p.strip() for p in re.split(r"\s+[|\-–—/]\s+|\s*\|\s*", name) if p.strip()]
    for p in parts:
        p = re.sub(r"\[[^\]]*\b(?:sdxl|pony|illustrious|xl|anima|flux|noob)[^\]]*\]", "", p,
                   flags=re.IGNORECASE)
        p = re.sub(r"\b(?:lora|locon|lycoris)\b", "", p, flags=re.IGNORECASE)
        p = re.sub(r"\s{2,}", " ", p).strip(" -–—|,")
        if p and not _NAME_NOISE.match(p):
            return p
    return (model_name or "").strip()


def _identity(model: dict, version: dict, source: str) -> dict:
    """What is kept about one LoRA once Civitai has said which it is."""
    words = [w.strip() for w in version.get("trainedWords") or [] if isinstance(w, str) and w.strip()]
    tags = [t for t in model.get("tags") or [] if isinstance(t, str)]
    return {
        "source": source,
        "checked": date.today().isoformat(),
        "civitai_model_id": model.get("id") or version.get("modelId"),
        "civitai_version_id": version.get("id"),
        "model": model.get("name"),
        "title": display_name(model.get("name") or ""),
        "version": version.get("name"),
        "base_model": version.get("baseModel"),
        "kind": kind_of(tags),
        "trigger_words": words,
    }


def _get(url: str, timeout: float = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "draftpool"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def civitai_search(query: str, bases: Optional[list[str]] = None) -> list[dict]:
    """Civitai's LoRA search for `query`, on `bases` only: models with their
    versions, files and tags.

    The base filter is what finds a LoRA at all. Unfiltered, the first twenty
    "hifumi" results were SD 1.5 and Pony Hifumis, and the Anima one that is
    installed was not among them. With the filter it is in the first ten.
    """
    params = [("query", query), ("types", "LORA"), ("limit", 100), ("nsfw", "true")]
    params += [("baseModels", b) for b in bases or ()]
    qs = urllib.parse.urlencode(params)
    return (_get(f"https://civitai.com/api/v1/models?{qs}") or {}).get("items") or []


def civitai_version(version_id: int) -> tuple[dict, dict]:
    """(model, version) for one Civitai version id, tags included."""
    v = _get(f"https://civitai.com/api/v1/model-versions/{int(version_id)}")
    m = {"id": v.get("modelId"), "name": (v.get("model") or {}).get("name"), "tags": []}
    try:
        full = _get(f"https://civitai.com/api/v1/models/{int(v['modelId'])}")
        m["tags"] = full.get("tags") or []
        m["name"] = full.get("name") or m["name"]
        m["description"] = full.get("description")
    except Exception:  # noqa: BLE001 - the kind is a nicety; the words are not
        log.info("Civitai model %s: no tags", v.get("modelId"))
    return m, v


def _queries(lora: dict) -> list[str]:
    """What to search Civitai for, at most three: its name, its name's words, those
    without version and training noise.

    The name Draw Things keeps is the download's, punctuation and capitals
    intact, and Civitai's search wants words: "AzazelAmeri" finds nothing,
    "Azazel Ameri" finds the page; "hifumi anima v3" finds nothing, "hifumi"
    finds the Blue Archive one.
    """
    stem = lora["name"] if lora.get("name") else re.sub(
        r"(_lora)?_(f16|f32|q8p|bf16)\.ckpt$", "", lora["file"])
    # a capital that starts a word ("AzazelAmeri", "Krea2Myth"), not one inside
    # an acronym ("LoRA", "IlluXL")
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z][a-z])|[_\-/.]+", " ", stem)
    words = re.sub(r"\s+", " ", words).strip()
    bare = re.sub(r"\b(?:v\d+(?:\.\d+)*|\d+|lora|illu(?:xl)?|il|xl|sdxl|pony|anima|base|"
                  r"epoch|style|flux|krea\d*)\b", " ", words, flags=re.IGNORECASE)
    bare = re.sub(r"\s+", " ", bare).strip()
    out: list[str] = []
    for q in (lora["name"], words, bare):
        if q and q.lower() not in (o.lower() for o in out):
            out.append(q)
    return out[:3]


def _candidate(model: dict, version: dict) -> dict:
    return {
        "civitai_version_id": version.get("id"),
        "title": display_name(model.get("name") or ""),
        "model": model.get("name"),
        "version": version.get("name"),
        "base_model": version.get("baseModel"),
        "kind": kind_of(model.get("tags") or []),
    }


def identify_auto(lora: dict, search: Callable[[str], list[dict]] = civitai_search) -> dict:
    """Find this LoRA on Civitai by its download's file name and architecture.

    Exactly one version for this architecture whose file is the one imported
    is the LoRA. Anything less certain is not taken: several such versions
    ("elaina.safetensors" is more than one Elaina), or none at all, leave it
    unidentified with up to five `candidates` -- the matching versions, else
    the search's results for this architecture -- for the user to choose
    from. Either way an answer, recorded so the search is not repeated;
    raises when Civitai could not be asked, which is not an answer.
    """
    want = _norm(lora["file"])
    bases = CIVITAI_BASES.get(lora.get("version") or "")
    none = {"source": "none", "checked": date.today().isoformat(), "candidates": [],
            "search": SEARCH_VERSION}
    if not bases:
        return none
    exact: dict[int, tuple[dict, dict]] = {}
    near: dict[int, tuple[dict, dict]] = {}
    for q in _queries(lora):
        for model in search(q, sorted(bases)):
            for version in model.get("modelVersions") or []:
                if version.get("baseModel") not in bases or not version.get("id"):
                    continue
                if any(_norm(f.get("name", "")) == want for f in version.get("files") or []):
                    exact[version["id"]] = (model, version)
                else:
                    near.setdefault(version["id"], (model, version))
    # every query is asked even after one finds the file: a second Elaina with
    # the same download name is what makes the first one a guess
    if len(exact) == 1:
        model, version = next(iter(exact.values()))
        return _identity(model, version, "match")
    pool = exact or near
    # one per Civitai model: its versions are the same LoRA retrained
    seen: set = set()
    for model, version in pool.values():
        if model.get("id") in seen:
            continue
        seen.add(model.get("id"))
        none["candidates"].append(_candidate(model, version))
        if len(none["candidates"]) == 5:
            break
    return none


def version_from_page(ref: str, arch: Optional[str], get: Callable[[str], Any] = _get,
                      file: Optional[str] = None) -> Optional[int]:
    """The version a model page's address means for this LoRA, or None if it is not a page.

    "civitai.com/models/3022131/ajitani-hifumi" names a model, not a
    version, and a character LoRA's model often has one version per base
    (Illustrious, Pony, Anima). The version whose download is `file` is the
    one; else the newest for this architecture. A page with no version for
    the architecture is refused rather than resolved to another base's: the
    Azazel Ameri page a user had to hand was the creator's SD 1.5 LoRA, and
    the SDXL one installed is on a page of its own. An address with
    ?modelVersionId= is a version already and is not this function's.
    """
    m = re.search(r"civitai\.com/models/(\d+)", ref)
    if not m or "modelVersionId" in ref:
        return None
    versions = (get(f"https://civitai.com/api/v1/models/{int(m.group(1))}") or {}).get("modelVersions") or []
    if not versions:
        raise ValueError("that Civitai model has no versions")
    if file:
        want = _norm(file)
        exact = [v for v in versions
                 if any(_norm(f.get("name", "")) == want for f in v.get("files") or [])]
        if exact:
            return int(exact[0]["id"])
    bases = CIVITAI_BASES.get(arch or "")
    if not bases:
        return int(versions[0]["id"])
    fitting = [v for v in versions if v.get("baseModel") in bases]
    if not fitting:
        have = ", ".join(sorted({str(v.get("baseModel")) for v in versions}))
        raise ValueError(f"that page has only {have} versions, and this LoRA is "
                         f"{arch_label(arch)}: the one you have is likely on a page of its own")
    return int(fitting[0]["id"])


def check_base(identity: dict, arch: Optional[str]) -> None:
    """Refuse a version made for another base than the LoRA on disk."""
    bases = CIVITAI_BASES.get(arch or "")
    base = identity.get("base_model")
    if bases and base and base not in bases:
        raise ValueError(f"that version is for {base}, and this LoRA is {arch_label(arch)}")


def identify_by_ref(version_id: int, facts: Callable[[int], tuple[dict, dict]] = civitai_version) -> dict:
    """The identity of the Civitai version the user named for a LoRA."""
    model, version = facts(version_id)
    return {**_identity(model, version, "user"), "advice": advice(model, version)}


# -- the author's strength -----------------------------------------------------

_LORA_TAG = re.compile(r"<lora:([^:>]+):\s*(-?\d+(?:\.\d+)?)\s*(?::[^>]*)?>", re.I)
_WEIGHT_WORD = re.compile(r"(?i)\b(?:lora\s+)?(?:weights?|strengths?)\b|权重|强度|重み|強度|ウェイト")
_WEIGHT_NUM = re.compile(r"(?<![\w.])-?(?:[0-2](?:\.\d+)?|\.\d+)(?![\w])")
# sentences with a weight in numbers that is not the LoRA's: hires-fix
# denoising, training settings
_NOT_ADVICE = re.compile(r"(?i)denois|hires|upscal|decay|learning|\blr\b|epoch|alpha|\bdim\b|clip\s*skip")


def sample_weights(version: dict) -> list[float]:
    """The weight this LoRA had on each of its author's example pictures.

    A version's `images` are the ones its author posted with it, and Civitai
    keeps each one's generation data: the LoRAs in `resources`, or failing
    that the `<lora:name:weight>` tags in the prompt. The LoRA is the
    resource whose name is one of this version's files -- an example often
    stacks another (Hifumi's are all made with a Blue Archive style LoRA too).
    """
    names = {_norm(f.get("name") or "") for f in version.get("files") or [] if isinstance(f, dict)}
    names.discard("")
    out: list[float] = []
    for im in version.get("images") or []:
        meta = (im or {}).get("meta") if isinstance(im, dict) else None
        if not isinstance(meta, dict):
            continue
        found = [r.get("weight") for r in meta.get("resources") or []
                 if isinstance(r, dict) and str(r.get("type", "")).lower() == "lora"
                 and _norm(str(r.get("name") or "")) in names]
        if not any(isinstance(w, (int, float)) for w in found):
            found = [float(w) for n, w in _LORA_TAG.findall(str(meta.get("prompt") or ""))
                     if _norm(n) in names]
        out += [float(w) for w in found
                if isinstance(w, (int, float)) and not isinstance(w, bool)][:1]
    return out


def weight_notes(*texts: Optional[str], limit: int = 2) -> list[str]:
    """The sentences of a description that give a LoRA weight in numbers.

    Shown as the author wrote them: "Works on: 0.6-1 weights" is a range and
    "start at 1.0, then adjust to taste" a starting point, and no rule would
    read both right. A description in two languages says it twice, so the
    mostly-ASCII sentences are preferred when there are any.
    """
    out: list[str] = []
    for text in texts:
        plain = re.sub(r"(?i)<br\s*/?>|</(?:p|li|h\d|div|tr)>", "\n", text or "")
        plain = html.unescape(re.sub(r"<[^>]+>", " ", plain))
        for line in re.split(r"\n|(?<=[.!?。])\s+", plain):
            # tags taken out leave "1.0 , then": the space goes, not the comma
            s = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(line.split()))
            if not s or _NOT_ADVICE.search(s):
                continue
            hit = next((m for m in _WEIGHT_WORD.finditer(s)
                        if _WEIGHT_NUM.search(s[max(0, m.start() - 30):m.end() + 30])), None)
            if not hit:
                continue
            if len(s) > 160:
                start = max(0, hit.start() - 70)
                s = ("…" if start else "") + s[start:start + 150].strip() + "…"
            # a page with one section per style repeats it, a full stop apart
            if s.rstrip(".!。 ").lower() not in {o.rstrip(".!。 ").lower() for o in out}:
                out.append(s)
    ascii_ = [s for s in out if sum(c.isascii() for c in s) >= 0.8 * len(s)]
    return (ascii_ or out)[:limit]


def advice(model: dict, version: dict) -> dict:
    """What the author's page says about strength: {samples, notes}."""
    return {"samples": sample_weights(version),
            "notes": weight_notes(version.get("description"), model.get("description"))}


def typical_weight(samples: list[float]) -> Optional[float]:
    """The author's usual weight: the median, to the slider's 0.05."""
    if not samples:
        return None
    s = sorted(samples)
    mid = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    return round(round(mid / 0.05) * 0.05, 2)


def with_advice(identity: Optional[dict],
                facts: Optional[Callable[[int], tuple[dict, dict]]] = None) -> Optional[dict]:
    """`identity` with the author's strength advice, fetched if it has none.

    For a match (the search's results carry neither the pictures' data nor
    the description) and for answers kept before advice was. A version
    Civitai no longer has is recorded as having none; any other failure
    raises and is asked again next time.
    """
    if (not identity or identity.get("source") not in ("match", "user")
            or "advice" in identity or not identity.get("civitai_version_id")):
        return identity
    try:
        model, version = (facts or civitai_version)(int(identity["civitai_version_id"]))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        return {**identity, "advice": {"samples": [], "notes": []}}
    return {**identity, "advice": advice(model, version)}


class Identities:
    """DATA_DIR/loras.json: what each installed LoRA was found to be, by file name."""

    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / IDENTITIES

    def all(self) -> dict[str, dict]:
        data = _read_json(self.path)
        # a copy: the parsed file is cached and shared
        return dict(data) if isinstance(data, dict) else {}

    def get(self, file: str) -> Optional[dict]:
        return self.all().get(file)

    def put(self, file: str, identity: Optional[dict]) -> None:
        data = self.all()
        if identity is None:
            data.pop(file, None)
        else:
            data[file] = identity
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True))
        tmp.replace(self.path)


def looked_up(identity: Optional[dict]) -> bool:
    """Whether `identity` is an answer to keep, rather than one to ask again."""
    if identity is None:
        return False
    if identity.get("source") == "none":
        return identity.get("search", 1) >= SEARCH_VERSION
    return True


def describe(lora: dict, identity: Optional[dict], model_version_: Optional[str],
             fixed_files: set[str]) -> dict:
    """One row of the LoRA dialog: what it is, and whether it fits this model."""
    ident = identity if identity and identity.get("source") in ("match", "user") else None
    if lora.get("empty"):
        fits, why = False, ("Draw Things' import of it holds no weights -- "
                            "delete it there and import it again")
    elif lora["accelerator"]:
        fits, why = False, "a speed LoRA: set in ⚙, with the steps it needs"
    elif lora["file"] in fixed_files:
        fits, why = False, "already part of a model's own settings"
    elif not lora.get("version") or not model_version_:
        fits, why = False, "Draw Things records no architecture to check it against"
    elif lora["version"] != model_version_:
        fits, why = False, f"made for {arch_label(lora['version'])}"
    else:
        fits, why = True, None
    adv = (ident or {}).get("advice")
    samples = list((adv or {}).get("samples") or [])
    author = typical_weight(samples)
    weight = lora["weight"]
    if author is not None and not lora.get("weight_set", True):
        weight = min(lora["weight_max"], max(lora["weight_min"], author))
    words = list((ident or {}).get("trigger_words") or [])
    if lora["prefix"] and lora["prefix"] not in words:
        words.insert(0, lora["prefix"])
    return {
        "file": lora["file"],
        "name": lora["name"],
        # worked out again from Civitai's name rather than read back, so a
        # better display_name reaches the answers already kept
        "title": (display_name(ident["model"]) if ident and ident.get("model")
                  else (ident or {}).get("title") or lora["name"]),
        "civitai_name": (ident or {}).get("model"),
        "kind": (ident or {}).get("kind"),
        "base_model": (ident or {}).get("base_model"),
        "trigger_words": words,
        "civitai_version_id": (ident or {}).get("civitai_version_id"),
        "civitai_model_id": (ident or {}).get("civitai_model_id"),
        "identified": (ident or {}).get("source"),
        "looked_up": looked_up(identity),
        "candidates": [] if ident else list((identity or {}).get("candidates") or []),
        "arch": arch_label(lora.get("version")),
        "version": lora.get("version"),
        "weight": weight,
        # the author's: their example pictures' weights and what the
        # description says; None until Civitai has been asked
        "author_weight": author,
        "author_samples": len(samples),
        "author_range": [min(samples), max(samples)] if samples else None,
        "weight_notes": list((adv or {}).get("notes") or []),
        "advice_known": adv is not None,
        "weight_min": lora["weight_min"],
        "weight_max": lora["weight_max"],
        "fits": fits,
        "why_not": why,
        "accelerator": lora["accelerator"] or lora["file"] in fixed_files,
    }


def add_words(prompt: str, words: list[str], opener: str = "") -> str:
    """`prompt` with each of `words` worked in after its opener, unless already there.

    A LoRA's trigger words go up front, where a tag model weighs them most and
    where the author's examples put them; after the model's opener, which has
    to stay first. A phrase the prompt already holds is not added twice.
    """
    have = prompt.lower()
    new = [w.strip().strip(",").strip() for w in words]
    new = [w for w in dict.fromkeys(new) if w and w.lower() not in have]
    if not new:
        return prompt
    body = prompt.lstrip()
    head = ""
    if opener and body[: len(opener)].lower() == opener.lower():
        head, body = body[: len(opener)], body[len(opener):].lstrip(" ,")
    joined = ", ".join(new)
    if head:
        return f"{head}, {joined}" + (f", {body}" if body else "")
    return joined + (f", {body}" if body else "")
