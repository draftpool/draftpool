/**
 * Smoke test for the LoRA dialog on a card, in a real browser.
 *
 *   node scripts/loras_smoke.mjs
 *   SMOKE_SHOTS=/some/dir node scripts/loras_smoke.mjs   # and screenshots
 *
 * Self-contained like combine_smoke.mjs: its own server on a spare port, a
 * throwaway data directory, rows seeded straight into the store. Needs `uv`,
 * puppeteer and one checkpoint installed in Draw Things. The LoRA list, the
 * Civitai identification and the passes are answered inside the browser, so it
 * does not depend on which LoRAs this machine has, nothing asks Civitai and
 * nothing renders: what is checked is what the page shows and sends.
 *
 * What only a browser can see: a ticked character LoRA opens to its name and
 * trigger words, the first word is put in for you and the chips add and take
 * out the rest, a strength typed is the one sent, a LoRA identified from a
 * candidate is redrawn as identified, a final's own LoRAs come ticked for its
 * Upscale and unticking them sends none, and the picks made on a model are
 * there again the next time. In the composer: the button follows the
 * selection, the picks are sent with every draft request and come back with
 * the session; on a draft's card, ticking a character the draft was not made
 * with says Faithful will not put it in.
 */
const { spawn, execFileSync } = await import("node:child_process");
const fs = await import("node:fs");
const os = await import("node:os");
const path = await import("node:path");

const { launchBrowser } = await import("./smoke_browser.mjs");

const PORT = process.argv[2] || "8573";
const BASE = `http://127.0.0.1:${PORT}`;
const ROOT = path.join(import.meta.dirname, "..");

let failed = 0;
const check = (name, ok, extra = "") => {
  if (!ok) failed++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? "  " + extra : ""}`);
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "draftpool-loras-"));
const server = spawn("uv", ["run", "uvicorn", "app.main:app", "--port", PORT], {
  cwd: ROOT,
  env: { ...process.env, DRAFTPOOL_DATA_DIR: dataDir },
  stdio: "ignore",
});
const stop = () => {
  server.kill();
  fs.rmSync(dataDir, { recursive: true, force: true });
};
process.on("exit", stop);

const api = async p => {
  const r = await fetch(BASE + p);
  if (!r.ok) throw new Error(`${r.status} ${p}: ${await r.text()}`);
  return r.json();
};
for (let i = 0; ; i++) {
  try { await api("/api/models"); break; } catch (e) {
    if (i > 60) { console.error("server never came up:", e.message); process.exit(2); }
    await sleep(500);
  }
}
const models = await api("/api/models");
const model = models.find(m => m.available && m.shown && !m.edit_only && m.supports_img2img !== false
  && m.can_upscale && (m.upscale_size_options || []).some(z => z > 1024));
if (!model) { console.error("needs an installed checkpoint that can upscale"); process.exit(2); }
console.log(`using ${model.key}`);

const ELAINA = "elaina_lora_f16.ckpt", INK = "ink_lora_f16.ckpt";
// a draft, and a final made from it with Elaina picked
const seed = `
import json, sys, io
from pathlib import Path
from PIL import Image
from app.sessions import Store
def png(c):
    b = io.BytesIO(); Image.new("RGB", (64, 64), c).save(b, format="PNG"); return b.getvalue()
st = Store(Path(sys.argv[1]))
s = st.create_session("loras smoke")
def mk(kind, color, parent=None, loras=None, size=768):
    g = st.create_generation(session_id=s.id, kind=kind, model_key=sys.argv[2],
        prompt="1girl", negative_prompt="", seed=5, width=size, height=size, steps=4,
        cfg=1.0, sampler=None, parent_id=parent, loras=loras or [])
    st.save_image(g, png(color)); st.set_status(g.id, "done"); return g.id
draft = mk("draft", (0, 0, 255))
final = mk("final", (255, 0, 0), parent=draft, size=1024, loras=[
    {"file": sys.argv[3], "weight": 0.6, "added": True, "label": "Elaina", "words": "3l4in4ch4n"}])
print(json.dumps(dict(session=s.id, draft=draft, final=final)))
`;
const ids = JSON.parse(execFileSync("uv", ["run", "python", "-c", seed, dataDir, model.key, ELAINA],
  { cwd: ROOT, encoding: "utf8" }));

let inkIdentified = false;
const rows = () => [
  { file: ELAINA, name: "Elaina", title: "Elaina イレイナ", civitai_name: "Pony XL - Elaina イレイナ",
    kind: "character", base_model: "Illustrious", trigger_words: ["3l4in4ch4n", "witch hat, black robe"],
    civitai_version_id: 20, civitai_model_id: 2, identified: "match", looked_up: true, candidates: [],
    arch: "SDXL", version: "sdxl_base_v0.9", weight_min: -1.5, weight_max: 2.5,
    // the author's examples: the server starts the slider there
    weight: 0.9, author_weight: 0.9, author_samples: 6, author_range: [0.9, 0.9],
    weight_notes: ["Works on: 0.6-1 weights"], advice_known: true,
    fits: true, why_not: null, accelerator: false },
  inkIdentified
    ? { file: INK, name: "ink", title: "Ink Style", kind: "style", base_model: "Illustrious",
        trigger_words: ["inky"], civitai_version_id: 31, civitai_model_id: 3, identified: "user",
        looked_up: true, candidates: [], author_weight: null, author_samples: 0, author_range: null,
        weight_notes: [], advice_known: true, arch: "SDXL", version: "sdxl_base_v0.9", weight: 1,
        weight_min: 0, weight_max: 1.5, fits: true, why_not: null, accelerator: false }
    : { file: INK, name: "ink", title: "ink", kind: null, base_model: null, trigger_words: [],
        civitai_version_id: null, identified: null, looked_up: true,
        candidates: [{ civitai_version_id: 31, title: "Ink Style", model: "Ink Style", version: "v1",
                       base_model: "Illustrious", kind: "style" }],
        arch: "SDXL", version: "sdxl_base_v0.9", weight: 1, weight_min: 0, weight_max: 1.5,
        fits: true, why_not: null, accelerator: false },
  { file: "hifumi_lora_f16.ckpt", name: "Hifumi", title: "Hifumi", kind: null, trigger_words: [],
    identified: null, looked_up: false, candidates: [], arch: "Anima", version: "cosmos2.5_2b",
    weight: 1, weight_min: -1.5, weight_max: 2.5, fits: false, why_not: "made for Anima (Cosmos 2B)",
    accelerator: false },
  { file: "dmd2_lora_f16.ckpt", name: "DMD2", title: "DMD2", trigger_words: [], identified: null,
    looked_up: false, candidates: [], fits: false, why_not: "a speed LoRA", accelerator: true,
    weight: 1, weight_min: -1.5, weight_max: 2.5 },
];

const browser = await launchBrowser();
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1000 });
const errors = [];
page.on("pageerror", e => { errors.push(String(e)); console.log("PAGEERROR", String(e)); });

const sent = { finalize: null, upscale: [], identify: null, drafts: [], edit: null };
const pending = (body, over) => JSON.stringify({
  id: "fffffffffff" + (sent.upscale.length + 1), session_id: ids.session, parent_id: ids.draft,
  model_key: model.key, prompt: "1girl", negative_prompt: "", seed: 5, width: 1536, height: 1536,
  steps: 20, cfg: 5, sampler: null, status: "pending", created_at: new Date().toISOString(), ...over,
});
await page.setRequestInterception(true);
page.on("request", async req => {
  const url = req.url();
  if (url.endsWith("/api/models") && req.method() === "GET") {
    // whatever this machine has installed, the model has LoRAs that fit
    const r = await fetch(url);
    const list = (await r.json()).map(m => m.key === model.key ? { ...m, lora_picks: 2 } : m);
    return req.respond({ status: 200, contentType: "application/json", body: JSON.stringify(list) });
  }
  if (url.includes("/api/loras?")) {
    return req.respond({ status: 200, contentType: "application/json", body: JSON.stringify({
      models: [{ key: model.key, label: model.label, arch: "SDXL" }], max: 6,
      loras: rows().map(r => ({ ...r, fits_models: r.fits ? [model.key] : [] })) }) });
  }
  if (/\/drafts$/.test(url) && req.method() === "POST") {
    sent.drafts.push(JSON.parse(req.postData()));
    return req.respond({ status: 200, contentType: "application/json", body: "[]" });
  }
  if (url.endsWith("/api/loras/identify")) {
    sent.identify = JSON.parse(req.postData());
    inkIdentified = true;
    return req.respond({ status: 200, contentType: "application/json", body: "{}" });
  }
  if (/\/finalize$/.test(url) && req.method() === "POST") {
    sent.finalize = JSON.parse(req.postData());
    return req.respond({ status: 200, contentType: "application/json",
                         body: pending(sent.finalize, { kind: "faithful" }) });
  }
  if (/\/edit$/.test(url) && req.method() === "POST") {
    sent.edit = JSON.parse(req.postData());
    return req.respond({ status: 200, contentType: "application/json",
                         body: pending(null, { kind: "edit", parent_id: ids.final }) });
  }
  if (/\/upscale$/.test(url) && req.method() === "POST") {
    sent.upscale.push(JSON.parse(req.postData()));
    return req.respond({ status: 200, contentType: "application/json",
                         body: pending(null, { kind: "upscale", parent_id: ids.final, width: 2048, height: 2048 }) });
  }
  req.continue();
});

await page.goto(BASE + "/", { waitUntil: "networkidle2" });
await page.waitForSelector(`#sessionPicker option[value="${ids.session}"]`, { timeout: 30000 });
await page.select("#sessionPicker", ids.session);
await page.waitForFunction(id => !!cards.get(id), {}, ids.final);
await sleep(500);

const btn = id => `.card[data-id="${id}"] [data-act="loras"]`;
const cardSel = await page.evaluate(id => {
  const c = cards.get(id); c.dataset.id = id; return true;
}, ids.draft);
await page.evaluate(id => { cards.get(id).dataset.id = id; }, ids.final);
check("a draft offers LoRA…", !!(await page.$(btn(ids.draft))));
check("a final offers LoRA…", !!(await page.$(btn(ids.final))));
const badge = await page.evaluate(id => cards.get(id).querySelector(".badge.lora")?.textContent, ids.final);
check("a final made with a LoRA says which", badge === "+Elaina", badge);

// -- the draft: pick Elaina and Ink, Faithful --------------------------------
await page.click(btn(ids.draft));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
const view = () => page.evaluate(() => {
  const v = document.querySelector("#viewer");
  const row = f => v.querySelector(`.loraRow[data-file="${f}"]`);
  const info = f => {
    const r = row(f);
    return r && {
      on: r.querySelector("input.pick").checked, open: !r.querySelector(".loraMore").hidden,
      who: r.querySelector(".who")?.textContent.trim() || null,
      chips: [...r.querySelectorAll(".chip.tw")].map(c => [c.dataset.w, c.classList.contains("selected")]),
      words: r.querySelector(".wordsBox").value, kind: r.querySelector(".loraKind")?.textContent || null,
      cands: [...r.querySelectorAll(".chip.cand")].map(c => c.dataset.ref),
      meta: r.querySelector(".loraMeta")?.textContent || "",
      strength: (r.querySelector(".authorW") || r.querySelector(".loraMore .hint"))?.textContent.replace(/\s+/g, " ").trim() || "",
      w: r.querySelector(".wNum").value,
    };
  };
  return {
    rows: [...v.querySelectorAll(".loraRow")].map(r => r.dataset.file),
    other: v.querySelector("#loraOther")?.textContent || "",
    adds: v.querySelector("#loraAdds")?.textContent || "",
    elaina: info("elaina_lora_f16.ckpt"), ink: info("ink_lora_f16.ckpt"),
  };
});
const shot = async name => process.env.SMOKE_SHOTS &&
  page.screenshot({ path: path.join(process.env.SMOKE_SHOTS, name + ".png") });
let s = await view();
check("only what fits is a row", JSON.stringify(s.rows) === JSON.stringify([ELAINA, INK]), JSON.stringify(s.rows));
check("the rest are named with why, speed LoRAs left out",
  /1 more installed/.test(s.other) && /made for Anima/.test(s.other) && !/DMD2/.test(s.other), s.other);
check("nothing ticked on a model never used", !s.elaina.on && !s.elaina.open);

await page.click(`#viewer .loraRow[data-file="${ELAINA}"] input.pick`);
s = await view();
check("ticked: a character shows its name", s.elaina.open && /Character: Elaina イレイナ/.test(s.elaina.who), s.elaina.who);
check("ticked: its first trigger word is put in and lit",
  s.elaina.words === "3l4in4ch4n" && s.elaina.chips[0][1] === true && s.elaina.chips[1][1] === false,
  JSON.stringify(s.elaina));
check("the prompt line says what is added", /3l4in4ch4n/.test(s.adds), s.adds);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] .chip.tw[data-w="witch hat, black robe"]`);
s = await view();
check("a chip adds its words", s.elaina.words === "3l4in4ch4n, witch hat, black robe" && s.elaina.chips[1][1], s.elaina.words);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] .chip.tw[data-w="3l4in4ch4n"]`);
s = await view();
check("and clicked again takes them out", s.elaina.words === "witch hat, black robe" && !s.elaina.chips[0][1], s.elaina.words);
check("the author's strength is on the line under the name", /author uses 0\.9/.test(s.elaina.meta), s.elaina.meta);
check("ticked: in full, with the description's own words, and the slider starts there",
  /Strength from its author: 0\.9 on 6 of their example pictures/.test(s.elaina.strength)
  && /“Works on: 0\.6-1 weights”/.test(s.elaina.strength) && s.elaina.w === "0.9", JSON.stringify(s.elaina));
await page.$eval(`#viewer .loraRow[data-file="${ELAINA}"] .wNum`, el => {
  el.value = "0.4"; el.dispatchEvent(new Event("change"));
});
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] .useW`);
s = await view();
check("Use puts the author's strength back", s.elaina.w === "0.9"
  && await page.$eval(`#viewer .loraRow[data-file="${ELAINA}"] .wRange`, el => el.value) === "0.9", s.elaina.w);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] .chip.tw[data-w="3l4in4ch4n"]`);
await page.$eval(`#viewer .loraRow[data-file="${ELAINA}"] .wNum`, el => {
  el.value = "0.8"; el.dispatchEvent(new Event("change"));
});
await shot("card-dialog");

await page.click(`#viewer .loraRow[data-file="${INK}"] input.pick`);
s = await view();
check("an unidentified one offers its candidates", s.ink.open && s.ink.kind === "unidentified"
  && JSON.stringify(s.ink.cands) === '["31"]', JSON.stringify(s.ink));
await page.click(`#viewer .loraRow[data-file="${INK}"] .chip.cand`);
await page.waitForFunction(() => document.querySelector('#viewer .loraRow[data-file="ink_lora_f16.ckpt"] .loraKind')?.textContent === "style");
s = await view();
check("picking a candidate identifies it", sent.identify?.file === INK && sent.identify?.ref === "31",
  JSON.stringify(sent.identify));
check("and it is redrawn as what it is, still ticked", s.ink.on && s.ink.kind === "style"
  && await page.$eval(`#viewer .loraRow[data-file="${INK}"] .loraTitle`, el => el.textContent) === "Ink Style",
  JSON.stringify(s.ink));
check("a page that gives no strength says so", /gives no strength: 1 is as trained/.test(s.ink.strength), s.ink.strength);

await page.click('#viewer [data-go="faithful"]');
await page.waitForFunction(() => !document.querySelector("#viewer").open);
check("Faithful sends the picks, strengths and words",
  JSON.stringify(sent.finalize) === JSON.stringify({ mode: "faithful", loras: [
    { file: ELAINA, weight: 0.8, words: "witch hat, black robe, 3l4in4ch4n" },
    { file: INK, weight: 1, words: "" }]}), JSON.stringify(sent.finalize));

// the same model again: the picks are there
await page.click(btn(ids.draft));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
s = await view();
check("the last picks on this model come back", s.elaina.on && s.ink.on && s.elaina.words === "witch hat, black robe, 3l4in4ch4n",
  JSON.stringify(s.elaina));
await page.click("#loraCancel");

// -- the final: its own LoRA ticked, Upscale ----------------------------------
await page.click(btn(ids.final));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
s = await view();
check("a final's own LoRA comes ticked at its strength", s.elaina.on && !s.ink.on
  && await page.$eval(`#viewer .loraRow[data-file="${ELAINA}"] .wNum`, el => el.value) === "0.6");
check("the final's dialog offers Upscale, not Faithful",
  !!(await page.$('#viewer [data-go="upscale"]')) && !(await page.$('#viewer [data-go="faithful"]')));
await page.click('#viewer [data-go="upscale"]');
await page.waitForFunction(() => !document.querySelector("#viewer").open);
const up = sent.upscale.at(-1) || {};
check("Upscale sends a size and the picture's LoRA",
  up.size > 1024 && JSON.stringify(up.loras) === JSON.stringify([{ file: ELAINA, weight: 0.6, words: "3l4in4ch4n" }]),
  JSON.stringify(up));

// -- the final again: Restyle, the same LoRA at the picture's own size --------
await page.click(btn(ids.final));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
check("the final's dialog offers Restyle beside Upscale, at the model's Faithful strength",
  !!(await page.$('#viewer [data-go="restyle"]'))
  && await page.$eval("#restyleStrength", el => +el.value) === ((model.final || {}).strength || 0.5));
await page.$eval("#restyleStrength", el => { el.value = "0.4"; });
await shot("final-dialog");
await page.click('#viewer [data-go="restyle"]');
await page.waitForFunction(() => !document.querySelector("#viewer").open);
const rs = sent.edit || {};
check("Restyle sends an img2img at its own size with the LoRAs, the steps left to the server",
  rs.prompt === "" && rs.strength === 0.4 && rs.full_size === true && rs.model_key === model.key
  && rs.steps === undefined
  && JSON.stringify(rs.loras) === JSON.stringify([{ file: ELAINA, weight: 0.6, words: "3l4in4ch4n" }]),
  JSON.stringify(rs));
check("and it is not an upscale", sent.upscale.length === 1, sent.upscale.length);

await page.click(btn(ids.final));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] input.pick`);
s = await view();
check("unticked, the line says none is", /No LoRA ticked/.test(s.adds), s.adds);
await page.click('#viewer [data-go="upscale"]');
await page.waitForFunction(() => !document.querySelector("#viewer").open);
check("and Upscale sends none, rather than inheriting",
  JSON.stringify((sent.upscale.at(-1) || {}).loras) === "[]", JSON.stringify(sent.upscale.at(-1)));

// -- a character ticked late on a draft: the dialog says Faithful will not do it
await page.evaluate(() => localStorage.removeItem("draftpool.loraPicks"));
await page.click(btn(ids.draft));
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
const advice = () => page.$eval("#loraAdvice", el => el.textContent);
check("no advice with nothing ticked", (await advice()) === "");
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] input.pick`);
const a = await advice();
check("a character the draft lacks: Faithful keeps the old figure, Finalize or draft with it",
  /not made with/.test(a) && /Finalize/.test(a) && /composer/.test(a), a);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] input.pick`);
await page.click(`#viewer .loraRow[data-file="${INK}"] input.pick`);
check("a style gets no warning", (await advice()) === "");
await page.click("#loraCancel");

// -- the composer ------------------------------------------------------------
await page.evaluate(key => {
  selectedModels = new Set([key]);
  chipEls.forEach((el, k) => el.classList.toggle("selected", selectedModels.has(k)));
  renderPlanLine();
}, model.key);
check("the composer offers LoRA… for a model that has one",
  await page.$eval("#loraBtn", el => !el.hidden && el.textContent === "LoRA…"));
await page.click("#loraBtn");
await page.waitForSelector(`#viewer .loraRow[data-file="${ELAINA}"]`);
s = await view();
check("the drafts' dialog starts with nothing ticked", !s.elaina.on && !s.ink.on);
await page.click(`#viewer .loraRow[data-file="${ELAINA}"] input.pick`);
await page.click('#viewer [data-go="use"]');
await page.waitForFunction(() => !document.querySelector("#viewer").open);
const line = await page.$eval("#loraLine", el => el.style.display !== "none" ? el.textContent : "");
await page.$eval("#generateRow", el => el.scrollIntoView());
await shot("composer");
check("Use: the button counts it and the line names it",
  (await page.$eval("#loraBtn", el => el.textContent)) === "LoRA (1)…" && /Elaina イレイナ/.test(line), line);
await page.$eval("#instruction", el => { el.value = "1girl, smiling"; el.dispatchEvent(new Event("input")); });
await page.click("#generateBtn");
await page.waitForFunction(() => true);
for (let i = 0; i < 20 && !sent.drafts.length; i++) await sleep(100);
check("Generate sends the picks with the drafts",
  sent.drafts.length > 0 && sent.drafts.every(d => JSON.stringify(d.loras) ===
    JSON.stringify([{ file: ELAINA, weight: 0.9, words: "3l4in4ch4n" }])), JSON.stringify(sent.drafts.map(d => d.loras)));
await sleep(1200);   // the composer is saved after a Generate
const saved = await (await fetch(`${BASE}/api/sessions/${ids.session}`)).json();
check("the picks are saved with the session's composer",
  (saved.prompts?.loras || []).map(l => l.file).join() === ELAINA, JSON.stringify(saved.prompts?.loras));
await page.evaluate(() => restoreComposer({}));
check("a session without them clears them", (await page.$eval("#loraBtn", el => el.textContent)) === "LoRA…"
  && await page.$eval("#loraLine", el => el.style.display === "none"));
await page.evaluate(st => restoreComposer(st), saved.prompts);
check("and its own come back with it", (await page.$eval("#loraBtn", el => el.textContent)) === "LoRA (1)…");
await page.evaluate(() => {
  selectedModels = new Set();
  renderPlanLine();
});
check("with no model selected the button stays while picks are set (to clear them)",
  await page.$eval("#loraBtn", el => !el.hidden));

check("no page errors", !errors.length, errors.join(" | "));
await browser.close();
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
