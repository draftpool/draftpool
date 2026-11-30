/**
 * Smoke test for the Enrich dialog, in a real browser.
 *
 *   node scripts/enrich_smoke.mjs
 *
 * Self-contained, like session_smoke.mjs: its own server on a spare port and a
 * throwaway data directory. The LLM is answered in the browser (window.api is
 * swapped for the two routes the dialog calls), so nothing is written by a
 * model and Ollama need not be running. What is checked is the dialog's state:
 * what each Develop round sends (the prompt as it stands, hand edits included,
 * and the directions already applied), Undo, the gate in front of the
 * variants, the stale warning, and what each way out of the dialog leaves in
 * the composer -- which is the part nothing on the server can see.
 */
const { spawn } = await import("node:child_process");
const fs = await import("node:fs");
const os = await import("node:os");
const path = await import("node:path");

const { launchBrowser } = await import("./smoke_browser.mjs");

const PORT = process.argv[2] || "8573";
const BASE = `http://127.0.0.1:${PORT}`;

let failed = 0;
const check = (name, ok, extra = "") => {
  if (!ok) failed++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? "  " + extra : ""}`);
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), "draftpool-smoke-"));
const server = spawn("uv", ["run", "uvicorn", "app.main:app", "--port", PORT], {
  cwd: path.join(import.meta.dirname, ".."),
  env: { ...process.env, DRAFTPOOL_DATA_DIR: dataDir },
  stdio: "ignore",
});
process.on("exit", () => {
  server.kill();
  fs.rmSync(dataDir, { recursive: true, force: true });
});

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

// one model of each dialect when the install has both, so the variants come
// back as two blocks; one is enough for everything else
const models = (await api("/api/models")).filter(m => m.available && m.shown && !m.edit_only);
const prose = models.find(m => m.prompt_style !== "tags");
const tags = models.find(m => m.prompt_style === "tags");
const picked = [prose, tags].filter(Boolean);
if (!picked.length) { console.error("no installed model to select"); process.exit(2); }
const dialects = picked.length;

const browser = await launchBrowser();
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1000 });
const errors = [];
page.on("pageerror", e => errors.push(String(e)));
await page.goto(BASE + "/", { waitUntil: "networkidle2" });

// The two LLM routes, answered here. Every body is recorded; /api/develop can
// be told to fail or to hang until released, for the late-reply check.
await page.evaluate(() => {
  const real = window.api;
  window.calls = [];
  window.developMode = "ok";
  window.api = (p, init) => {
    if (p === "/api/develop") {
      window.calls.push({ p, body: init.body });
      const n = window.calls.filter(c => c.p === p).length;
      if (window.developMode === "fail") return Promise.reject(new Error("Ollama is down"));
      if (window.developMode === "hang")
        return new Promise(r => { window.release = () => r({ prompt: "LATE REPLY", negative_prompt: "" }); });
      return Promise.resolve({ prompt: `DEVELOPED ${n}`, negative_prompt: "" });
    }
    if (p === "/api/enrich") {
      window.calls.push({ p, body: init.body });
      const s = init.body.style === "tags" ? "T" : "P";
      return Promise.resolve({ variants: Array.from({ length: init.body.k },
        (_, i) => ({ prompt: `${s} WRITTEN ${i + 1} FROM ${init.body.instruction}`, negative_prompt: "" })) });
    }
    return real(p, init);
  };
}, );
await page.evaluate(keys => {
  selectedModels = new Set(keys);
  chipEls.forEach((el, k) => el.classList.toggle("selected", selectedModels.has(k)));
}, picked.map(m => m.key));

const WORDS = "a fox asleep in snow";
const setVal = (sel, text) => page.evaluate((s, t) => {
  const el = document.querySelector(s);
  el.value = t;
  el.dispatchEvent(new Event("input", { bubbles: true }));
}, sel, text);
const calls = p => page.evaluate(p => window.calls.filter(c => c.p === p).map(c => c.body), p);
const val = sel => page.$eval(sel, el => el.value);
const shown = sel => page.evaluate(s => {
  const el = document.querySelector(s);
  return !!el && !el.closest("[hidden]") && document.querySelector("#viewer").open;
}, sel);
const dialogOpen = () => page.$eval("#viewer", v => v.open && !!v.querySelector("#enrichPane"));
const composer = () => page.evaluate(() => ({
  instruction: document.querySelector("#instruction").value,
  written: [...document.querySelectorAll("#variants .vgroup .variant")].map(d => ({
    label: d.dataset.label, prompt: d.querySelector(".vprompt").value })),
}));
const waitFor = cond => page.waitForFunction(cond, { timeout: 3000 }).then(() => true, () => false);

// -- the gate in front of the dialog
await setVal("#instruction", "");
await page.click("#enrichBtn");
check("an empty prompt box opens no dialog", !(await dialogOpen()));
await setVal("#instruction", WORDS);
await page.click("#enrichBtn");
check("Enrich opens the dialog", await dialogOpen());
check("the prompt starts as the author's words", (await val("#enPrompt")) === WORDS);
check("the variants' controls wait behind the gate",
  !(await shown("#enWrite")) && await shown("#enOn"));
check("and nothing can be used yet", await page.$eval("#enUse", b => b.disabled));

// -- step 1: develop, a round at a time
await page.click("#enDevelop");
await waitFor(() => document.querySelector("#enPrompt").value === "DEVELOPED 1");
let sent = await calls("/api/develop");
check("a first round with no direction sends the words and no earlier ones",
  sent[0].words === WORDS && sent[0].prompt === WORDS && sent[0].direction === ""
    && sent[0].earlier.length === 0, JSON.stringify(sent[0]));
check("its reply replaces the prompt", (await val("#enPrompt")) === "DEVELOPED 1");
check("and the round is listed", (await page.$$eval("#enHistory li", l => l.length)) === 1);

await setVal("#enPrompt", "DEVELOPED 1, EDITED BY HAND");
await page.type("#enDirection", "colder, blue hour");
await page.keyboard.press("Enter");
await waitFor(() => document.querySelector("#enPrompt").value === "DEVELOPED 2");
await page.type("#enDirection", "tighter on the face");
await page.click("#enDevelop");
await waitFor(() => document.querySelector("#enPrompt").value === "DEVELOPED 3");
sent = await calls("/api/develop");
check("Enter in the direction box develops", sent.length === 3, String(sent.length));
check("a round sends the prompt as it stands, hand edits included",
  sent[1].prompt === "DEVELOPED 1, EDITED BY HAND", sent[1].prompt);
check("and every direction already applied, blank rounds left out",
  JSON.stringify(sent[2].earlier) === JSON.stringify(["colder, blue hour"])
    && sent[2].direction === "tighter on the face", JSON.stringify(sent[2]));
check("the direction box empties after a round", (await val("#enDirection")) === "");
check("every selected model is named", JSON.stringify(sent[2].model_keys.sort())
  === JSON.stringify(picked.map(m => m.key).sort()));

await page.click("#enUndo");
check("Undo puts back the prompt before the last direction",
  (await val("#enPrompt")) === "DEVELOPED 2", await val("#enPrompt"));
check("and takes that direction off the list",
  (await page.$$eval("#enHistory li", l => l.map(x => x.textContent))).join("|")
    === "made into a full prompt|colder, blue hour");
await page.type("#enDirection", "again");
await page.click("#enDevelop");
await waitFor(() => /DEVELOPED 4/.test(document.querySelector("#enPrompt").value));
sent = await calls("/api/develop");
check("an undone direction is not sent as applied",
  JSON.stringify(sent[3].earlier) === JSON.stringify(["colder, blue hour"]),
  JSON.stringify(sent[3].earlier));

await page.evaluate(() => { window.developMode = "fail"; });
await page.click("#enDevelop");
check("a failed round says why, in the dialog",
  await waitFor(() => /Ollama is down/.test(document.querySelector("#enErr").textContent)));
check("and leaves the prompt alone", (await val("#enPrompt")) === "DEVELOPED 4");
await page.evaluate(() => { window.developMode = "ok"; });

// -- step 2: the variants
await page.click("#enOn");
check("past the gate the variants' controls show", await shown("#enWrite"));
await page.$eval("#enK", el => { el.value = "2"; });
await page.select("#enMode", "hold");
await page.click("#enWrite");
await waitFor(() => document.querySelectorAll("#enVariants .enVar").length > 0);
const enrichSent = await calls("/api/enrich");
check("one request per dialect, from the developed prompt",
  enrichSent.length === dialects && enrichSent.every(b => b.instruction === "DEVELOPED 4"
    && b.k === 2 && b.mode === "hold"), JSON.stringify(enrichSent));
check("the variants show in the dialog",
  (await page.$$eval("#enVariants .enVar", l => l.length)) === 2 * dialects);
check("and can be used", await page.$eval("#enUse", b => !b.disabled));
check("the error from the failed round is cleared", await page.$eval("#enErr", e => e.hidden));

await setVal("#enPrompt", "DEVELOPED 4, TOUCHED");
check("changing the prompt flags the variants as stale", await shown("#enStale"));
await setVal("#enPrompt", "DEVELOPED 4");
check("and changing it back clears the flag", !(await shown("#enStale")));

// a cancelled dialog changes nothing in the composer
const before = await composer();
await page.click("#enCancel");
check("Cancel closes the dialog", !(await dialogOpen()));
let c = await composer();
check("and leaves the composer as it was", JSON.stringify(c) === JSON.stringify(before));

// -- the way out that keeps everything
await page.click("#enrichBtn");
await page.click("#enOn");
await page.click("#enWrite");
await waitFor(() => document.querySelectorAll("#enVariants .enVar").length > 0);
await page.evaluate(() => {
  const boxes = document.querySelectorAll("#enVariants .enVprompt");
  boxes[0].value = "WRITTEN AND EDITED";
  document.querySelectorAll("#enVariants .vdrop")[1].click();
});
await setVal("#enPrompt", "THE PROMPT TO USE");
await page.click("#enUse");
c = await composer();
check("Use closes the dialog", !(await dialogOpen()));
check("the developed prompt replaces the prompt box", c.instruction === "THE PROMPT TO USE", c.instruction);
check("the variants land below it, edits kept and the dropped one gone",
  c.written.length === 2 * dialects - 1 && c.written[0].prompt === "WRITTEN AND EDITED",
  JSON.stringify(c.written));
check("each is named, and the names start at 1",
  c.written.every(w => /^[VPT]\d+$/.test(w.label)) && /1$/.test(c.written[0].label),
  JSON.stringify(c.written.map(w => w.label)));
await sleep(600);
const sid = await page.evaluate(() => session?.id);
const saved = sid && await api(`/api/sessions/${sid}`);
check("the session is created and keeps the prompt and the variants",
  saved && saved.instruction === "THE PROMPT TO USE"
    && saved.prompts.groups.flatMap(g => g.variants).length === 2 * dialects - 1,
  JSON.stringify(saved && { i: saved.instruction, g: saved.prompts?.groups?.length }));
check("the dialog remembers the count and the mode",
  await page.evaluate(() => enrichK === 2 && enrichMode === "hold"));

// writing twice and cancelling spends no names
await page.click("#enrichBtn");
await page.click("#enOn");
await page.click("#enWrite");
await waitFor(() => document.querySelectorAll("#enVariants .enVar").length > 0);
await page.click("#enCancel");
await page.click("#enrichBtn");
await page.click("#enOn");
await page.click("#enWrite");
await waitFor(() => document.querySelectorAll("#enVariants .enVar").length > 0);
await page.click("#enUse");
c = await composer();
check("a cancelled set spends no names", /2$/.test(c.written[0].label), c.written[0].label);

// -- the prompt alone
await page.click("#enrichBtn");
await page.click("#enUsePrompt");
c = await composer();
check("Use the prompt only, unchanged, keeps the blocks below it",
  c.written.length === 2 * dialects, JSON.stringify(c.written.length));
await page.click("#enrichBtn");
await setVal("#enPrompt", "ONLY THIS PROMPT");
await page.click("#enUsePrompt");
c = await composer();
check("changed, it replaces the box and takes the old blocks away",
  c.instruction === "ONLY THIS PROMPT" && c.written.length === 0, JSON.stringify(c));

// -- a reply that arrives after the dialog is gone
await page.click("#enrichBtn");
await page.evaluate(() => { window.developMode = "hang"; });
await page.click("#enDevelop");
const inFlight = (await calls("/api/develop")).length;
await page.focus("#enDirection");
await page.keyboard.press("Enter");
check("Enter while a round is out does not send a second one",
  (await calls("/api/develop")).length === inFlight);
await page.click("#enCancel");
await page.evaluate(() => window.release());
await sleep(200);
c = await composer();
check("a late reply writes nowhere", c.instruction === "ONLY THIS PROMPT"
  && !(await page.evaluate(() => document.body.innerHTML.includes("LATE REPLY"))));

console.log(errors.length ? "PAGE ERRORS:\n" + errors.join("\n") : "no page errors");
await browser.close();
process.exit(failed || errors.length ? 1 : 0);
