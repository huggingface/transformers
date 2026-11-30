import { GPT2Tokenizer, PRETOKENIZE_ALTERNATIVES, pairPositions, vocabJsonKey } from "./tokenizer.js";
import { RemoteSafetensors, loadStaticWeights, EmbeddingRows, POSITION_ROWS, loadMlp0, loadFullModel, fullModelBytes, N_LAYER } from "./weights.js";
import {
  CFG, forward, headProfile, cosine, sinusoidal, dot, mlpForward, blockForward, finalNorm, logits, softmaxT, topK, gelu, D_FF,
} from "./model.js";
import { T } from "./i18n.js";
import { initTraining, renderTraining } from "./training.js";
import { initEmbeddingTraining, renderEmbeddingTraining, renderEmbInit } from "./embedding.js";
import {
  h, s, fmt, pct, int, tokChip, tokText, tokTip, tokPlain, heatRows, heatImage, matrixGrid, cellSize, bars, lineChart,
  attentionLines, legend, seqLegend, robustScale, divergingRGB, sequentialRGB, showTip, hideTip, resetPalette,
  fill, mono, stepper, player, isDark,
} from "./viz.js";

const MAX_TOKENS = 48;
const CODE_BASE =
  "https://github.com/D2718281828nis/ML-Transformers/blob/0ade1caa356dce6b70ef8293addeb0898f177206/src/transformers/models/gpt2/";
const ASSETS = new URL("../assets/gpt2", import.meta.url).href;
const D = CFG.nEmbd;
const HD = CFG.headDim;
const utf8 = new TextEncoder();

const state = {
  enc: null,
  tokens: [],
  truncated: false,
  res: null,
  focus: 0,
  head: 7,
  mask: true,
  bpeChunk: 0,
  bpeStep: 0,
  posView: "learned",
  scoreCell: null,
  computeMs: 0,
  blockView: "pre",
  temp: 1,
  deep: null, // all 12 blocks, once the full model is loaded
};
let tokenizer = null;
let st = null;
let W = null;
let emb = null;
let weightsError = null;
let M = null; // block-1 MLP weights
let mlpError = null;
let FULL = null; // { layers, lnfW, lnfB, wte }
const full = { status: "idle", error: null, base: 0, total: 0 };
let downloading = 0;
let runId = 0;
const bpePlayer = player();

const $ = (id) => document.getElementById(id);
const input = $("text");

// ───────────── boot ─────────────
main();

async function main() {
  for (const a of document.querySelectorAll("a.code[data-code]")) a.href = CODE_BASE + a.dataset.code;
  const fromUrl = new URLSearchParams(location.search).get("text");
  if (fromUrl != null) input.value = fromUrl.slice(0, Number(input.maxLength) || 240);
  setupTex();
  setupTopbar();
  setupHoverAndFocus();
  setupScrollSpy();
  renderExamples();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    resetPalette();
    renderAll();
  });

  setStatus("loading", T.loadingTokenizer);
  try {
    tokenizer = await GPT2Tokenizer.load(ASSETS);
  } catch (e) {
    setStatus("error", T.tokenizerError(e.message));
    return;
  }
  let timer = 0;
  input.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => update(input.value), 160);
  });
  initTraining(tokenizer);
  initEmbeddingTraining();
  update(input.value);
  loadWeights();
}

async function loadWeights() {
  weightsError = null;
  W = null;
  renderModelSections();
  setStatus("loading", T.downloadingWeights, 0);
  st = new RemoteSafetensors(undefined, { onProgress });
  emb = new EmbeddingRows(st);
  downloading++;
  try {
    W = await loadStaticWeights(st);
  } catch (e) {
    weightsError = e;
    setStatus("error", T.weightsError(e.message), null, true);
    renderModelSections();
    return;
  } finally {
    downloading--;
  }
  compute();
  loadMlp();
}

const mb = (bytes) => (bytes / 1e6).toFixed(1);

function onProgress(loaded, expected) {
  if (downloading) setStatus("loading", T.weightsProgress(mb(loaded), mb(expected)), expected ? loaded / expected : 0);
  if (full.status === "loading") {
    const done = Math.max(0, loaded - full.base);
    for (const el of document.querySelectorAll(".gate-progress > span")) el.style.width = `${Math.min(100, (done / full.total) * 100)}%`;
    for (const el of document.querySelectorAll(".gate-progress-text")) el.textContent = T.gateLoading(mb(done), mb(full.total));
  }
}

// The second half of block 1. Fetched after the attention weights so sections 1–4 appear first.
async function loadMlp() {
  if (M || !st) return M;
  mlpError = null;
  renderMlp();
  downloading++;
  try {
    M = await loadMlp0(st);
  } catch (e) {
    mlpError = e;
    renderMlp();
    renderStack();
    return null;
  } finally {
    downloading--;
  }
  if (state.res) state.res.mlp = mlpForward(state.res.resid, M);
  readyStatus();
  renderMlp();
  renderStack();
  return M;
}

// Opt-in: blocks 2–12, ln_f and the whole token-embedding matrix.
async function loadFull() {
  if (FULL || full.status === "loading") return;
  full.status = "loading";
  full.error = null;
  try {
    if (!M && !(await loadMlp())) throw mlpError || new Error("MLP weights missing");
    full.base = st.loaded;
    full.total = fullModelBytes(st);
    renderStack();
    renderOutput();
    downloading++;
    try {
      FULL = await loadFullModel(st, W, M);
    } finally {
      downloading--;
    }
    full.status = "ready";
  } catch (e) {
    full.status = "error";
    full.error = e;
    readyStatus();
    renderStack();
    renderOutput();
    return;
  }
  if (state.res) runDeep(runId);
  else readyStatus();
}

function readyStatus() {
  if (downloading) return;
  const deep = state.deep ? T.deepStats(state.deep.ms.toFixed(0)) : "";
  setStatus("ready", T.readyStats(mb(st.loaded), state.computeMs.toFixed(0)) + deep);
}

const tick = () => new Promise((r) => setTimeout(r, 0));

// All 12 blocks for every token, one block per tick so the page stays responsive.
async function runDeep(id) {
  const res = state.res;
  state.deep = null;
  const t0 = performance.now();
  let x = res.x;
  const hidden = [x];
  const layers = [];
  for (let l = 0; l < N_LAYER; l++) {
    await tick();
    if (id !== runId) return;
    if (!downloading) setStatus("loading", T.runningLayer(l + 1), l / N_LAYER);
    const b = blockForward(x, FULL.layers[l]);
    layers.push(b);
    x = b.out;
    hidden.push(x);
  }
  if (id !== runId) return;
  state.deep = { hidden, layers, lens: new Map(), pending: new Set(), ms: performance.now() - t0 };
  readyStatus();
  renderStack();
  renderOutput();
}

// Logit lens + final prediction for one token: ln_f and W_Eᵀ applied to the stream after
// every block (13 products with the 38.6 M-number matrix), computed on demand.
async function ensureLens(i) {
  const deep = state.deep;
  if (!deep || deep.lens.has(i) || deep.pending.has(i)) return;
  deep.pending.add(i);
  const next = i + 1 < state.tokens.length ? state.tokens[i + 1].id : null;
  const final = logits(finalNorm(deep.hidden[N_LAYER][i], FULL.lnfW, FULL.lnfB), FULL.wte);
  const finalTop = topK(final, 1)[0];
  const rows = [];
  for (let l = 0; l <= N_LAYER; l++) {
    await tick();
    if (state.deep !== deep) return;
    const z = l === N_LAYER ? final : logits(finalNorm(deep.hidden[l][i], FULL.lnfW, FULL.lnfB), FULL.wte);
    const p = softmaxT(z);
    const top = topK(p, 5);
    rows.push({ top, p: top.map((v) => p[v]), pFinal: p[finalTop], pNext: next == null ? null : p[next] });
  }
  deep.pending.delete(i);
  deep.lens.set(i, { rows, final, finalTop, next });
  if (state.deep !== deep || state.focus !== i) return;
  renderLens();
  renderOutput();
}

function update(text) {
  const enc = tokenizer.encode(text);
  state.enc = enc;
  state.truncated = enc.tokens.length > MAX_TOKENS;
  state.tokens = enc.tokens.slice(0, MAX_TOKENS);
  state.focus = Math.max(0, state.tokens.length - 1);
  state.scoreCell = null;
  let best = 0;
  enc.chunks.forEach((c, i) => {
    if (c.steps.length > enc.chunks[best].steps.length) best = i;
  });
  state.bpeChunk = best;
  state.bpeStep = 0;
  bpePlayer.stop();
  const n = enc.tokens.length;
  $("input-meta").textContent = n ? T.tokens(n) : "";
  for (const b of document.querySelectorAll("#examples button")) b.setAttribute("aria-pressed", String(b.dataset.ex === text));
  const sw = $("lang-switch");
  if (sw) sw.href = `${sw.dataset.base ||= sw.getAttribute("href")}?text=${encodeURIComponent(text)}`;
  setFocusStyle();
  renderTokenization();
  renderTraining(enc);
  state.res = null;
  state.deep = null;
  if (W) compute();
  else renderModelSections();
}

async function compute() {
  const id = ++runId;
  if (!state.tokens.length) {
    state.res = null;
    renderModelSections();
    setStatus("ready", T.ready);
    return;
  }
  const ids = state.tokens.map((t) => t.id);
  if (ids.some((i) => !emb.rows.has(i))) setStatus("loading", T.fetchingEmb, null);
  let rows;
  try {
    rows = await emb.get(ids);
  } catch (e) {
    if (id !== runId) return;
    weightsError = e;
    setStatus("error", T.embError(e.message), null, true);
    renderModelSections();
    return;
  }
  if (id !== runId) return;
  weightsError = null;
  const t0 = performance.now();
  state.res = forward(rows, W);
  if (M) state.res.mlp = mlpForward(state.res.resid, M);
  state.computeMs = performance.now() - t0;
  state.deep = null;
  readyStatus();
  renderModelSections();
  if (FULL) runDeep(id);
}

function setText(t) {
  input.value = t;
  update(t);
}

function setFocus(i) {
  if (i === state.focus || i >= state.tokens.length) return;
  state.focus = i;
  state.scoreCell = null;
  setFocusStyle();
  renderModelSections();
}

function setHead(hd) {
  if (hd === state.head) return;
  state.head = hd;
  state.scoreCell = null;
  renderAttention();
}

function renderAll() {
  if (!state.enc) return;
  renderTokenization();
  renderTraining(state.enc, true);
  renderEmbeddingTraining();
  renderModelSections();
}

function renderModelSections() {
  renderEmbedding();
  renderPosition();
  renderAttention();
  renderMlp();
  renderStack();
  renderOutput();
}

// ───────────── chrome: status, examples, hover, scroll spy, KaTeX ─────────────
function setStatus(kind, text, progress = null, retry = false) {
  const el = $("status");
  el.dataset.state = kind;
  el.querySelector(".status-text").textContent = text;
  el.title = text;
  el.querySelector(".status-bar > span").style.width = progress == null ? "100%" : `${Math.round(progress * 100)}%`;
  el.querySelector("button")?.remove();
  if (retry) el.append(h("button", { type: "button", onclick: () => (W ? compute() : loadWeights()) }, T.retry));
}

function renderExamples() {
  $("examples").append(...T.examples.map((ex) => h("button", { type: "button", "data-ex": ex, onclick: () => setText(ex) }, ex)));
  for (const el of document.querySelectorAll(".example-link")) {
    el.setAttribute("role", "button");
    el.tabIndex = 0;
    const go = () => setText(el.dataset.example);
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), go()));
  }
}

function setupHoverAndFocus() {
  let hover = null;
  document.addEventListener("pointerover", (e) => {
    const t = e.target.closest?.("[data-tok]");
    const v = t ? t.dataset.tok : null;
    if (v === hover) return;
    hover = v;
    $("hover-style").textContent =
      v == null ? "" : `.tok[data-tok="${v}"]{box-shadow:0 0 0 2px var(--ink)} g[data-tok="${v}"] rect{stroke:var(--ink);stroke-width:1.5px}`;
  });
  document.addEventListener("click", (e) => {
    const t = e.target.closest?.("[data-tok]");
    if (t && state.res) setFocus(Number(t.dataset.tok));
  });
}

function setFocusStyle() {
  $("focus-style").textContent = `.tok[data-tok="${state.focus}"]{outline:2px solid var(--accent);outline-offset:1px}`;
}

function setupTopbar() {
  const bar = $("topbar");
  const set = () => document.documentElement.style.setProperty("--topbar-h", `${bar.offsetHeight}px`);
  new ResizeObserver(set).observe(bar);
  set();
}

function setupScrollSpy() {
  const nav = $("pipeline");
  const links = [...nav.querySelectorAll("a")];
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const obs = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        const a = byId.get(e.target.id);
        links.forEach((l) => l.classList.toggle("active", l === a));
        if (a) nav.scrollTo({ left: a.offsetLeft - nav.clientWidth / 2 + a.offsetWidth / 2, behavior: "smooth" });
      }
    },
    { rootMargin: "-40% 0px -55% 0px" },
  );
  for (const id of byId.keys()) if ($(id)) obs.observe($(id));
}

function setupTex() {
  const render = () => {
    if (!window.katex) return;
    for (const el of document.querySelectorAll(".tex[data-tex]:not([data-done])")) {
      try {
        window.katex.render(el.dataset.tex, el, { throwOnError: false, displayMode: !!el.closest(".formula") });
        el.dataset.done = "1";
      } catch {
        /* keep the plain-text fallback */
      }
    }
  };
  $("katex-js")?.addEventListener("load", render);
  render();
}

// ───────────── small builders ─────────────
const labelFor = (t, extra) => h("span", { class: "tok-label" }, tokChip(t), extra ? h("span", { class: "mono" }, extra) : null);
const hex = (b) => b.toString(16).toUpperCase().padStart(2, "0");

function placeholder(box) {
  box.replaceChildren();
  if (!state.tokens.length) {
    box.append(h("div", { class: "placeholder" }, T.phType));
  } else if (weightsError) {
    box.append(
      h("div", { class: "placeholder error" },
        T.phError(weightsError.message),
        h("button", { class: "btn", type: "button", onclick: () => (W ? compute() : loadWeights()) }, T.retry)),
    );
  } else {
    box.append(h("div", { class: "placeholder" }, h("span", { class: "spinner" }), T.phLoading));
  }
}

// Header row of a viz box: title (text and/or nodes) on the left, controls/legend on the right.
function vizHead(title, right = []) {
  return h("div", { class: "viz-head" }, h("div", { class: "panel-title", style: { margin: 0 } }, title), h("div", { class: "viz-head-right" }, right));
}

const argmax = (arr) => {
  let b = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i;
  return b;
};
const norm = (v) => Math.sqrt(dot(v, v));

// ═════════════ 1. Tokenization ═════════════
function renderTokenization() {
  renderPretok();
  renderBPE();
  renderIds();
}

function selectChunk(i) {
  state.bpeChunk = i;
  state.bpeStep = 0;
  bpePlayer.stop();
  renderPretok();
  renderBPE();
}

const chunkButton = (c, i, sub) =>
  h("button", { class: "chunk", type: "button", "aria-pressed": String(i === state.bpeChunk), onclick: () => selectChunk(i) },
    h("span", { class: "chunk-text" }, tokText(c.text)),
    h("span", { class: "chunk-kind" }, sub));

function renderPretok() {
  const box = $("viz-pretok");
  box.replaceChildren();
  const { chunks } = state.enc;
  if (!chunks.length) return box.append(h("div", { class: "placeholder" }, T.phStart));
  box.append(
    h("div", { class: "panel-title" }, T.chunksTitle(chunks.length)),
    h("div", { class: "chunks" }, chunks.map((c, i) => chunkButton(c, i, `#${c.alt} ${T.altShort[c.alt]}`))),
    altTable(chunks),
  );
}

// The 12 alternatives of the pre-tokenization regex, with the chunks of this text each one caught.
function altTable(chunks) {
  const byAlt = new Map();
  for (const c of chunks) byAlt.set(c.alt, [...(byAlt.get(c.alt) || []), c]);
  return h("div", { style: { marginTop: "18px" } },
    h("div", { class: "panel-title" }, T.altTableTitle),
    h("div", { class: "scroll-x" },
      h("table", { class: "alt-table" },
        h("thead", null, h("tr", null, T.altCols.map((c) => h("th", null, c)))),
        h("tbody", null, T.altRows.map(({ alts: [a0, a1], desc, ex }) => {
          const idx = Array.from({ length: a1 - a0 + 1 }, (_, i) => a0 + i);
          const used = idx.flatMap((k) => byAlt.get(k) || []);
          return h("tr", { class: used.length ? "used" : null },
            h("td", { class: "num" }, a0 === a1 ? a0 : `${a0}–${a1}`),
            // A leading literal space is shown as ␣ so it is visible.
            h("td", null, h("code", null, idx.map((k) => PRETOKENIZE_ALTERNATIVES[k - 1].replace(/^ /, "␣")).join("  "))),
            h("td", null, desc),
            h("td", { class: "ex" }, ex),
            h("td", null, used.length
              ? h("span", { class: "chunks mini" }, used.map((c) => h("span", { class: "chunk-text" }, tokText(c.text))))
              : h("span", { class: "muted" }, T.altUnused)));
        })))),
  );
}

function renderBPE() {
  const box = $("viz-bpe");
  box.replaceChildren();
  const { chunks } = state.enc;
  if (!chunks.length) return;
  const chunk = chunks[state.bpeChunk];
  const K = chunk.steps.length;
  const k = Math.min(state.bpeStep, K);
  const word = k === 0 ? Array.from(chunk.byteStr) : chunk.steps[k - 1].after;
  const next = chunk.steps[k];

  box.append(
    h("div", { class: "panel-title" }, T.chunk),
    h("div", { class: "chunks", style: { marginBottom: "14px" } }, chunks.map((c, i) => chunkButton(c, i, T.merges(c.steps.length)))),
  );

  // characters → bytes → byte symbols
  const groups = Array.from(chunk.text).map((ch) =>
    h("div", { class: "byte-group", style: { flexDirection: "column", alignItems: "center" } },
      h("span", { class: "byte-col" }, h("span", { class: "ch" }, ch === " " ? "␣" : ch === "\n" ? "↵" : ch === "\t" ? "⇥" : ch)),
      h("div", { style: { display: "flex", gap: "3px" } },
        [...utf8.encode(ch)].map((b) =>
          h("div", { class: "byte-col" },
            h("span", { class: "hex" }, hex(b)),
            h("span", { class: "arrow-d" }, "↓"),
            h("span", { class: "bu" }, tokenizer.byteEncoder.get(b)))))));
  box.append(h("div", { class: "panel-title" }, T.bytesTitle), h("div", { class: "bpe-bytes" }, groups));

  const go = (v) => {
    bpePlayer.stop();
    state.bpeStep = Math.max(0, Math.min(K, v));
    renderBPE();
  };
  box.append(
    h("div", { class: "panel-title" }, T.mergeStep(k, K)),
    stepper({ k, K, go, playing: bpePlayer.playing, onPlay: () => bpePlayer.toggle(() => state.bpeStep, (v) => (state.bpeStep = v), K, renderBPE) }),
  );

  // symbols
  const hot = new Set();
  if (next) for (const p of pairPositions(word, next.pair)) hot.add(p).add(p + 1);
  const fresh = new Set(k > 0 ? chunk.steps[k - 1].positions : []);
  const done = k === K;
  box.append(
    h("div", { class: "bpe-symbols" },
      word.map((sym, i) => {
        const tok = done ? chunk.tokens[i] : null;
        return h("span", {
          class: `sym${hot.has(i) ? " pair" : ""}${fresh.has(i) && !hot.has(i) && !done ? " just-merged" : ""}${tok ? " final" : ""}`,
          style: tok ? `--tc: var(--tok${tok.index % 10})` : null,
          "data-tok": tok ? tok.index : null,
          title: `${T.bytesTip}: ${tokenizer.tokenBytes(sym).map(hex).join(" ")}`,
        }, sym);
      })),
  );

  const msg = h("div", { class: "bpe-msg" });
  if (next) {
    const where = pairPositions(word, next.pair).length;
    msg.append(...T.nextMerge(h("b", null, `#${int(next.rank + 1)}`), mono(next.pair[0]), mono(next.pair[1]), mono(next.pair.join("")), where > 1 ? T.inPlaces(where) : ""));
  } else if (word.length === 1 && K === 0) {
    msg.append(T.singleByte);
  } else {
    msg.append(
      K ? T.doneMerging : T.nothingMerges,
      T.becomes(chunk.tokens.length),
      h("span", { class: "tok-row", style: { display: "inline-flex", verticalAlign: "middle" } }, chunk.tokens.map((t) => tokChip(t, { showId: true }))),
    );
  }
  box.append(msg);

  if (word.length > 1) {
    const cands = [];
    for (let i = 0; i < word.length - 1; i++) cands.push({ pair: `${word[i]} ${word[i + 1]}`, r: tokenizer.ranks.get(word[i] + " " + word[i + 1]) });
    const minR = Math.min(...cands.map((c) => c.r ?? Infinity));
    box.append(
      h("div", { class: "panel-title", style: { marginTop: "12px" } }, T.pairsTitle),
      h("ul", { class: "merge-list" },
        cands.map((c) =>
          h("li", null, h("button", { type: "button", tabindex: -1, "aria-current": String(c.r === minR && c.r !== undefined), class: c.r === undefined ? "done" : null },
            `${c.pair}  ${c.r === undefined ? T.notInList : "#" + int(c.r + 1)}`)))),
    );
  }

  if (K) {
    box.append(
      h("div", { class: "panel-title", style: { marginTop: "12px" } }, T.historyTitle),
      h("ol", { class: "merge-list" },
        chunk.steps.map((stp, i) =>
          h("li", null, h("button", { type: "button", class: i < k ? "done" : null, "aria-current": String(i === k - 1), onclick: () => go(i + 1) },
            `${i + 1}. ${stp.pair[0]} + ${stp.pair[1]}`)))),
    );
  }
}

// ───────────── 1.3 token IDs ─────────────
function idOrigin(tok) {
  if (tok.id === tokenizer.vocabSize - 1) return T.originSpecial;
  if (tok.id < 256) return T.originByte(hex(tokenizer.byteDecoder.get(tok.str)));
  const [a, b] = tokenizer.merges[tok.id - 256].split(" ");
  return T.originMerge(tok.id - 255, mono(a), mono(b));
}

function renderIds() {
  const box = $("viz-ids");
  box.replaceChildren();
  const { enc } = state;
  const toks = state.tokens;
  if (!toks.length) return;
  const chars = Array.from(enc.text).length;
  const bytes = utf8.encode(enc.text).length;
  const stat = (n, label) => h("span", null, h("b", null, n), label);
  const uniq = [...new Map(toks.map((t) => [t.id, t])).values()];
  box.append(
    h("div", { class: "tok-row" }, toks.map((t) => tokChip(t, { showId: true }))),
    h("div", { class: "stats" },
      stat(chars, T.stChars(chars)),
      stat(bytes, T.stBytes(bytes)),
      stat(enc.chunks.length, T.stChunks(enc.chunks.length)),
      stat(enc.tokens.length, T.stTokens(enc.tokens.length)),
      stat((chars / enc.tokens.length).toFixed(1), T.stPerToken)),
    h("div", { class: "ids-array" }, h("span", { class: "k" }, T.modelInput), `[${toks.map((t) => t.id).join(", ")}]`),
    h("div", { class: "panel-title", style: { marginTop: "18px" } }, T.vocabTitle),
    h("div", { class: "scroll-x" },
      h("table", { class: "sm-table vocab-table" },
        h("thead", null, h("tr", null, T.vocabCols.map((c) => h("th", null, c)))),
        h("tbody", null, uniq.map((t) =>
          h("tr", null,
            h("td", null, tokChip(t)),
            h("td", null, mono(`${vocabJsonKey(t.str)}: ${t.id}`)),
            h("td", null, h("b", null, t.id)),
            h("td", { class: "origin" }, idOrigin(t))))))),
    h("div", { class: "panel-title", style: { marginTop: "16px" } }, T.rangesTitle),
    h("div", { class: "id-ranges" }, T.ranges.map(([r, d], i) => h("div", { class: `rng rng${i}` }, h("b", { class: "mono" }, r), h("span", null, d)))),
  );
  if (toks.some((t) => t.partial)) box.append(h("div", { class: "callout" }, T.partialNote));
  if (state.truncated) box.append(h("div", { class: "callout warn" }, T.truncated(enc.tokens.length, MAX_TOKENS)));
}

// ═════════════ 2. Token embedding ═════════════
function renderEmbedding() {
  const wte = $("viz-wte");
  const sim = $("viz-sim");
  const { res } = state;
  renderEmbInit({ res, tokens: state.tokens, focus: state.focus, placeholder });
  if (!res) return placeholder(wte), placeholder(sim);
  const toks = state.tokens;
  const n = toks.length;
  const scale = robustScale(res.tokEmb);

  fill(wte,
    vizHead(T.wteTitle(n), legend(scale)),
    h("div", { class: "emb-layout" }, matrixSchematic(toks), h("div", null,
      heatRows(res.tokEmb, {
        labels: toks.map((t) => labelFor(t, `#${t.id}`)),
        scale,
        describe: (r, d, v) => T.wteTip(tokTip(toks[r]), int(toks[r].id), d, fmt(v, 4)),
      }),
      focusValues("e", res.tokEmb[state.focus], toks[state.focus], `W_E[${toks[state.focus].id}]`),
      h("p", { class: "sub" }, T.wteSub))),
  );

  const size = cellSize(n, 520);
  let best = null;
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
    if (toks[i].id === toks[j].id) continue;
    const c = cosine(res.tokEmb[i], res.tokEmb[j]);
    if (!best || c > best.c) best = { i, j, c };
  }
  fill(sim,
    vizHead(T.simTitle, legend(1, { digits: 0 })),
    matrixGrid({
      n, size,
      rowLabels: toks.map((t) => tokChip(t)),
      colLabels: toks.map((t) => tokChip(t)),
      cell: (i, j) => {
        const c = cosine(res.tokEmb[i], res.tokEmb[j]);
        return {
          bg: divergingRGB(c, 1),
          text: fmt(c, 2),
          tip: `cos(${tokTip(toks[i])}, ${tokTip(toks[j])}) = <b>${fmt(c, 3)}</b>${toks[i].id === toks[j].id ? `<br>${T.sameToken}` : ""}`,
        };
      },
    }),
    best ? h("p", { class: "sub" }, T.mostSimilar(tokChip(toks[best.i]), tokChip(toks[best.j]), fmt(best.c, 2))) : null,
  );
}

function matrixSchematic(toks) {
  const uniq = [...new Map(toks.map((t) => [t.id, t])).values()].sort((a, b) => a.id - b.id);
  const W0 = 220;
  const top = 34;
  const matX = 18;
  const matW = 54;
  const H = Math.max(300, uniq.length * 17 + top + 26);
  const matH = H - top - 22;
  const svg = s("svg", { class: "matrix-svg", viewBox: `0 0 ${W0} ${H}`, role: "img", "aria-label": T.matAria });
  svg.append(
    s("text", { class: "caption", x: matX, y: 12 }, T.matCaption),
    s("text", { class: "dimtext", x: matX, y: 27 }, T.matCols),
    s("rect", { class: "mat", x: matX, y: top, width: matW, height: matH, rx: 3 }),
    s("text", { class: "dimtext", x: matX + matW + 4, y: top + 8 }, T.matRow0),
    s("text", { class: "dimtext", x: matX + matW + 4, y: top + matH }, T.matRowLast),
  );
  // place labels without overlap
  const ys = uniq.map((t) => top + (t.id / CFG.nVocab) * matH);
  const lab = [];
  let prev = top + 14;
  for (const y of ys) {
    const ly = Math.max(y, prev + 16);
    lab.push(ly);
    prev = ly;
  }
  if (prev > top + matH - 12) for (let i = lab.length - 1, lim = top + matH - 12; i >= 0; i--, lim -= 16) lab[i] = Math.min(lab[i], lim);
  uniq.forEach((t, i) => {
    const y = ys[i];
    const ly = lab[i];
    const txt = `#${t.id} ${tokPlain(t.text)}`;
    const label = txt.length > 18 ? txt.slice(0, 17) + "…" : txt;
    const g = s("g", { "data-tok": t.index, style: "cursor:pointer" });
    g.append(
      s("line", { class: "rowline", x1: matX, x2: matX + matW, y1: y, y2: y, style: "stroke: var(--ink)" }),
      s("path", { class: "leader", d: `M ${matX + matW} ${y} C ${matX + matW + 14} ${y}, ${matX + matW + 14} ${ly}, ${matX + matW + 26} ${ly}` }),
      s("rect", { x: matX + matW + 26, y: ly - 7.5, width: 8 + label.length * 6.7, height: 15, rx: 3, style: `fill: var(--tok${t.index % 10})` }),
      s("text", { x: matX + matW + 30, y: ly + 4 }, label),
    );
    svg.append(g);
  });
  return svg;
}

function focusValues(sym, vec, tok, expr) {
  const first = Array.from(vec.slice(0, 8), (v) => fmt(v, 3)).join(", ");
  return h("div", { class: "vals" }, tokChip(tok), " ", h("span", { class: "k" }, `${sym} = ${expr} = `), `[${first}, ${T.more(vec.length - 8)}]`);
}

// ═════════════ 3. Positional encoding ═════════════
const SIN_DIMS = [0, 64, 192, 400]; // fast → slow waves
const posCache = {};

// Everything about one position table (learned or sinusoidal) that 3.1 shows.
function positionTable(kind) {
  if (posCache[kind]) return posCache[kind];
  const rows = Array.from({ length: POSITION_ROWS }, (_, r) => (kind === "learned" ? W.wpe.subarray(r * D, (r + 1) * D) : sinusoidal(r)));
  const P = rows.length;
  // How much each dimension varies along positions 1..P-1, and how smoothly (lag-1 autocorrelation).
  const dims = [];
  for (let d = 0; d < D; d++) {
    let m = 0;
    for (let r = 1; r < P; r++) m += rows[r][d];
    m /= P - 1;
    let v = 0;
    let ac = 0;
    for (let r = 1; r < P; r++) {
      const c = rows[r][d] - m;
      v += c * c;
      if (r > 1) ac += c * (rows[r - 1][d] - m);
    }
    dims.push({ d, std: Math.sqrt(v / (P - 1)), ac: v ? ac / v : 0 });
  }
  const top = kind === "learned" ? [...dims].sort((a, b) => b.std - a.std).slice(0, 4).map((x) => x.d) : SIN_DIMS;
  const norms = rows.map(norm);
  const sorted = norms.slice(1).sort((a, b) => a - b);
  posCache[kind] = {
    rows, top,
    sim: rows.map((a) => rows.map((b) => cosine(a, b))),
    scale: kind === "learned" ? robustScale(rows, 0.95) : 1,
    smoothDims: dims.filter((x) => x.ac > 0.9 && x.std > 0.02).length,
    row0Ratio: norms[0] / sorted[sorted.length >> 1],
  };
  return posCache[kind];
}

function renderPosition() {
  const wpe = $("viz-wpe");
  const sum = $("viz-sum");
  const { res } = state;
  if (!res) return placeholder(wpe), placeholder(sum);
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const learned = state.posView === "learned";
  const P = positionTable(state.posView);
  const used = Math.min(n, POSITION_ROWS);
  const viewBtn = (key, label) =>
    h("button", { type: "button", "aria-pressed": String(state.posView === key), onclick: () => ((state.posView = key), renderPosition()) }, label);

  const simCanvas = heatImage((r) => P.sim[r], POSITION_ROWS, POSITION_ROWS, {
    scale: 1,
    rowPx: 2,
    describe: (r, c, v) => T.posSimTip(r, c, fmt(v, 3)),
  });
  simCanvas.style.maxWidth = "256px";

  fill(wpe,
    vizHead(learned ? T.wpeTitle(POSITION_ROWS) : T.sinTitle(POSITION_ROWS),
      [h("span", { class: "seg-toggle" }, viewBtn("learned", T.learned), viewBtn("sin", T.sinusoidal)), legend(P.scale)]),
    h("div", { class: "pos-image" },
      h("div", { class: "pos-axis" }, h("span", null, T.pos(0)), h("span", null, T.pos(POSITION_ROWS - 1))),
      heatImage((r) => P.rows[r], POSITION_ROWS, D, {
        scale: P.scale,
        rowPx: 2,
        bracket: [0, used],
        describe: (r, d, v) => T.wpeTip(r, d, fmt(v, 4), r < n ? tokTip(toks[r]) : null),
      }),
      h("span"), h("div", { class: "heat-axis" }, h("span", null, T.dim(0)), h("span", null, T.dim(D - 1)))),
    h("p", { class: "sub" }, learned ? T.wpeSub(used, P.smoothDims) : T.sinSub),
    h("div", { class: "viz-row", style: { marginTop: "16px" } },
      h("div", { class: "grow" },
        h("div", { class: "panel-title" }, learned ? T.topDims : T.someWaves),
        lineChart(P.top.map((d) => ({ label: T.dim(d), values: P.rows.map((r) => r[d]) })), { mark: used }),
        h("p", { class: "sub" }, learned ? T.curvesLearned : T.curvesSin)),
      h("div", { style: { flex: "0 1 280px" } },
        h("div", { class: "panel-title" }, T.posSimTitle),
        simCanvas,
        h("p", { class: "sub" }, T.posSimSub, learned ? T.row0(P.row0Ratio.toFixed(1)) : ""))),
    learned
      ? h("div", { style: { marginTop: "14px" } },
          h("div", { class: "panel-title" }, T.rowsUsed),
          heatRows(res.posEmb, {
            labels: toks.map((t, r) => labelFor(t, T.pos(r))),
            scale: robustScale(res.posEmb, 0.95),
            describe: (r, d, v) => T.posRowTip(r, tokTip(toks[r]), d, fmt(v, 4)),
          }))
      : null,
  );

  // 3.2 sum, for the selected token
  const trio = [res.tokEmb[i], res.posEmb[i], res.x[i]];
  const sc = robustScale(trio);
  const dup = findDuplicate(toks);
  const [lt, lp, lx] = T.sumLabels;
  fill(sum,
    vizHead([T.selectedToken, tokChip(toks[i]), T.atPosition(i)], legend(sc)),
    heatRows(trio, {
      labels: [h("span", null, lt, h("sub", null, "i")), h("span", null, lp, h("sub", null, "i")), h("b", null, lx, h("sub", null, "i"))],
      scale: sc,
      rowHeight: 22,
      describe: (_r, d) => `${tokTip(toks[i])} · ${T.dim(d)}<br>e ${fmt(trio[0][d], 4)} + p ${fmt(trio[1][d], 4)} = <b>x ${fmt(trio[2][d], 4)}</b>`,
    }),
    h("div", { class: "panel-title", style: { marginTop: "18px" } }, T.allX(n)),
    heatRows(res.x, {
      labels: toks.map((t, r) => labelFor(t, T.pos(r))),
      scale: robustScale(res.x),
      describe: (r, d, v) => `${tokTip(toks[r])} · ${T.dim(d)}<br>e ${fmt(res.tokEmb[r][d], 4)} + p ${fmt(res.posEmb[r][d], 4)} = <b>${fmt(v, 4)}</b>`,
    }),
    n >= 2 ? pcaPlot(res, toks) : null,
    dup
      ? h("div", { class: "callout" }, T.dup(tokChip(toks[dup[0]]), dup[0], dup[1], h("b", null, fmt(cosine(res.x[dup[0]], res.x[dup[1]]), 3))))
      : h("div", { class: "callout" },
          T.tryRepeat(h("span", { class: "example-link", role: "button", tabindex: 0, onclick: () => setText(T.repeatExample) }, T.repeatExample))),
  );
}

function findDuplicate(toks) {
  const seen = new Map();
  for (const t of toks) {
    if (seen.has(t.id)) return [seen.get(t.id), t.index];
    seen.set(t.id, t.index);
  }
  return null;
}

// ═════════════ 4. Self-attention ═════════════
function renderAttention() {
  const ids = ["viz-ln", "viz-qkv", "viz-scores", "viz-mask", "viz-softmax", "viz-weighted", "viz-heads", "viz-proj"];
  const { res } = state;
  if (!res) {
    $("attn-controls").replaceChildren();
    ids.forEach((id) => placeholder($(id)));
    return;
  }
  const profiles = res.heads.map((hd) => headProfile(hd.probs));
  renderControls(profiles);
  renderLN();
  renderQKV();
  renderScores();
  renderMask();
  renderSoftmax();
  renderWeighted();
  renderHeads(profiles);
  renderProj();
}

function renderControls(profiles) {
  const toks = state.tokens;
  fill($("attn-controls"),
    h("div", { class: "ctl" },
      h("span", { class: "lbl" }, T.head),
      h("div", { class: "head-pick" },
        profiles.map((p, hd) =>
          h("button", { type: "button", "aria-pressed": String(hd === state.head), title: `${T.headN(hd)}: ${T.headDesc[p.label]}`, onclick: () => setHead(hd) },
            hd, h("small", null, T.headTag[p.label]))))),
    h("div", { class: "ctl tokens" },
      h("span", { class: "lbl" }, T.query),
      h("div", { class: "tok-row tight" }, toks.map((t) => tokChip(t)))),
  );
}

function renderLN() {
  const i = state.focus;
  lnPanel($("viz-ln"), state.res.x[i], state.res.ln[i], W.lnW, W.lnB, "x");
}

// The three stages of one LayerNorm for the selected token: input, standardized, scaled + shifted.
function lnPanel(box, x, L, gamma, beta, sym) {
  const i = state.focus;
  const t = state.tokens[i];
  const describe = (_r, d) =>
    T.lnTip(tokTip(t), d, fmt(x[d], 3), fmt(L.mean, 3), fmt(L.std, 3), fmt(L.norm[d], 3), fmt(gamma[d], 3), fmt(beta[d], 3), fmt(L.out[d], 3));
  const one = (vec, label) => {
    const sc = robustScale([vec]);
    return h("div", { style: { marginBottom: "10px" } },
      h("div", { class: "viz-head", style: { marginBottom: "4px" } }, h("span", { style: { fontSize: "14px" } }, label), legend(sc)),
      heatRows([vec], { scale: sc, rowHeight: 20, describe, axis: false }));
  };
  const range = (v) => `${T.range} ${fmt(Math.min(...v), 2)} … ${fmt(Math.max(...v), 2)}`;
  fill(box,
    vizHead([T.selectedToken, tokChip(t)]),
    one(x, h("span", null, sym, h("sub", null, "i"), ` · ${range(x)}`)),
    one(L.norm, h("span", null, `(${sym}`, h("sub", null, "i"), " − μ) / σ", ` · ${T.meanStd}`)),
    one(L.out, h("b", null, `${sym}\u0302`, h("sub", null, "i"), ` = γ ⊙ … + β · ${range(L.out)}`)),
    h("div", { class: "stats" },
      h("span", null, h("b", null, fmt(L.mean, 4)), T.mean),
      h("span", null, h("b", null, fmt(L.std, 4)), T.std),
      h("span", null, h("b", null, "768"), T.lnDims)),
  );
}

function renderQKV() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const hd = state.head;
  const seg = [hd * HD, (hd + 1) * HD];
  const rowHeight = n > 16 ? 8 : n > 10 ? 11 : 14;
  const shape = (cls, name, dims, sub) => h("div", { class: `shape ${cls}` }, name, h("small", null, dims), sub ? h("small", null, sub) : null);
  const group = (key, name, cls, mats) => {
    const sc = robustScale(mats);
    return h("div", { class: "qkv-group" },
      h("div", { class: "panel-title" }, h("span", { class: `${cls}-ink` }, `${key} · ${name}`), legend(sc)),
      heatRows(mats, {
        labels: toks.map((t) => tokChip(t)),
        scale: sc,
        rowHeight,
        boundaries: HD,
        segment: seg,
        describe: (r, d, v) => T.qkvTip(key.toLowerCase(), tokTip(toks[r]), d, Math.floor(d / HD), d % HD, fmt(v, 3)),
        onPick: (_r, d) => setHead(Math.floor(d / HD)),
      }));
  };
  fill($("viz-qkv"),
    h("div", { class: "shapes" },
      shape("", "X̂", `${n} × 768`),
      h("span", { class: "op" }, "·"),
      shape("", "W_qkv", "768 × 2304", "c_attn"),
      h("span", { class: "op" }, "+ b ="),
      shape("", "QKV", `${n} × 2304`),
      h("span", { class: "op" }, "→"),
      shape("q", "Q", `${n} × 768`),
      shape("k", "K", `${n} × 768`),
      shape("v", "V", `${n} × 768`),
      h("span", { class: "op" }, "→"),
      shape("", T.heads12, T.eachShape(n))),
    h("p", { class: "sub", style: { marginTop: 0 } }, T.qkvSub(hd, seg[0], seg[1] - 1)),
    group("Q", T.queries, "q", res.q),
    group("K", T.keys, "k", res.k),
    group("V", T.values, "v", res.v),
  );
}

function scoreGrid(n, size, cell) {
  const toks = state.tokens;
  return matrixGrid({
    n, size,
    corner: h("span", null, T.corner[0], h("br"), T.corner[1]),
    rowLabels: toks.map((t) => tokChip(t)),
    colLabels: toks.map((t) => tokChip(t)),
    cell,
  });
}

function renderScores() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const hd = res.heads[state.head];
  const size = cellSize(n, 460);
  const sc = robustScale(hd.scores, 1);
  const pinned = state.scoreCell || [state.focus, argmax(hd.probs[state.focus])];
  const inspector = h("div", { class: "inspector" });
  const inspect = (i, j) => fillInspector(inspector, i, j);
  const grid = scoreGrid(n, size, (i, j) => {
    const v = hd.scores[i][j];
    return {
      bg: divergingRGB(v, sc),
      text: fmt(v, 1),
      cls: `${j > i ? "future" : ""}${i === pinned[0] && j === pinned[1] ? " sel" : ""}`,
      tip: T.scoreTip(tokTip(toks[i]), tokTip(toks[j]), fmt(v, 3), j > i),
      onEnter: () => inspect(i, j),
      onClick: () => {
        state.scoreCell = [i, j];
        renderScores();
      },
    };
  });
  grid.addEventListener("pointerleave", () => inspect(...pinned));
  inspect(...pinned);
  fill($("viz-scores"),
    vizHead(T.scoresTitle(state.head, n), legend(sc, { digits: 1 })),
    h("div", { class: "viz-row" }, h("div", null, grid, h("p", { class: "axis-note" }, T.fadedNote)), inspector),
  );
}

function fillInspector(box, i, j) {
  const { res } = state;
  const toks = state.tokens;
  const hd = res.heads[state.head];
  const q = hd.q[i];
  const k = hd.k[j];
  const prod = Float32Array.from(q, (v, d) => v * k[d]);
  const sum = hd.scores[i][j];
  const qkScale = robustScale([q, k], 1);
  const top = [...prod.keys()].sort((a, b) => Math.abs(prod[b]) - Math.abs(prod[a])).slice(0, 3);
  const tip = (d) => T.prodTip(d, fmt(q[d], 3), fmt(k[d], 3), fmt(prod[d], 3));
  fill(box,
    h("div", { class: "panel-title" }, T.inspector),
    h("div", { class: "eq" }, T.qOf, tokChip(toks[i]), T.kOf, tokChip(toks[j]), " = ", h("b", null, fmt(sum, 3))),
    h("div", { class: "bars-block" }, h("div", { class: "lbl" }, h("span", { class: "q-ink" }, T.qBars(i, state.head))), bars(q, { scale: qkScale, describe: tip })),
    h("div", { class: "bars-block" }, h("div", { class: "lbl" }, h("span", { class: "k-ink" }, T.kBars(j, state.head))), bars(k, { scale: qkScale, describe: tip })),
    h("div", { class: "bars-block" },
      h("div", { class: "lbl" }, h("span", null, `${T.products} q`, h("sub", null, "d"), " × k", h("sub", null, "d")), h("span", null, T.sumIs(fmt(sum, 3)))),
      bars(prod, { scale: robustScale([prod], 1), describe: tip })),
    h("div", { class: "contrib" }, T.largest, top.map((d) => `${T.dim(d)} (${fmt(prod[d], 2)})`).join(", "), T.largestTail(fmt(sum, 2), fmt(sum / 8, 3))),
  );
}

function renderMask() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const hd = res.heads[state.head];
  const size = cellSize(n, 460);
  const finite = hd.scaled.map((row, i) => row.filter((_, j) => !state.mask || j <= i));
  const sc = robustScale(finite, 1);
  const grid = scoreGrid(n, size, (i, j) => {
    if (state.mask && j > i) return { cls: "masked", text: "−∞", tip: T.maskedTip(tokTip(toks[i]), tokTip(toks[j])) };
    const v = hd.scaled[i][j];
    return { bg: divergingRGB(v, sc), text: fmt(v, 2), cls: i === state.focus ? "rowsel" : "", tip: `${fmt(hd.scores[i][j], 3)} ÷ 8 = <b>${fmt(v, 3)}</b>` };
  });
  // Why scale: compare the top weight in the selected row with and without ÷√64.
  const i = state.focus;
  const raw = hd.scores[i];
  const upto = state.mask ? i : n - 1;
  const softTop = (row, div) => {
    let m = -Infinity;
    for (let j = 0; j <= upto; j++) m = Math.max(m, row[j] / div);
    let total = 0;
    for (let j = 0; j <= upto; j++) total += Math.exp(row[j] / div - m);
    return 1 / total;
  };
  const toggle = h("label", { class: "toggle" }, h("input", { type: "checkbox", checked: state.mask }), T.causalMask);
  toggle.querySelector("input").addEventListener("change", (e) => {
    state.mask = e.target.checked;
    renderMask();
    renderSoftmax();
    renderWeighted();
  });
  fill($("viz-mask"),
    vizHead(T.maskTitle(state.head), [toggle, legend(sc, { digits: 1 })]),
    grid,
    !state.mask ? h("div", { class: "callout warn" }, T.maskOffWarn) : null,
    n > 1 ? h("div", { class: "callout" }, T.whyScale(tokChip(toks[i]), h("b", null, pct(softTop(raw, 8))), h("b", null, pct(softTop(raw, 1))))) : null,
  );
}

const probsOf = (hd) => (state.mask ? hd.probs : hd.probsNoMask);
const maskOffTag = () => (state.mask ? null : h("span", { class: "maskoff" }, T.maskOffTag));

function renderSoftmax() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const hd = res.heads[state.head];
  const P = probsOf(hd);
  const size = cellSize(n, 420);
  const i = state.focus;
  const grid = scoreGrid(n, size, (r, j) => {
    const p = P[r][j];
    if (state.mask && j > r) return { cls: "masked", text: "0", tip: T.maskedWeight };
    return {
      bg: sequentialRGB(p),
      text: p >= 0.995 ? "1" : fmt(p, 2).replace(/^0/, ""),
      cls: r === i ? "rowsel" : "",
      tip: `${tokTip(toks[r])} → ${tokTip(toks[j])}: <b>${pct(p, 1)}</b>`,
    };
  });
  // Row breakdown for the selected token.
  const upto = state.mask ? i : n - 1;
  const ex = [];
  let total = 0;
  for (let j = 0; j <= upto; j++) {
    ex.push(Math.exp(hd.scaled[i][j]));
    total += ex[j];
  }
  const fmtE = (v) => (v >= 1e4 || v < 1e-3 ? v.toExponential(2) : v.toPrecision(3));
  const table = h("table", { class: "sm-table" },
    h("thead", null, h("tr", null, T.smCols.map((c) => h("th", null, c)))),
    h("tbody", null, ex.map((e, j) =>
      h("tr", null,
        h("td", null, tokChip(toks[j])),
        h("td", null, fmt(hd.scaled[i][j], 3)),
        h("td", null, fmtE(e)),
        h("td", null, pct(e / total, 1)),
        h("td", { class: "barcell" }, h("div", { class: "wbar", style: { width: `${(e / total) * 100}%` } }))))),
    h("tfoot", null, h("tr", null, h("td", null, T.sum), h("td", null, ""), h("td", null, fmtE(total)), h("td", null, "100%"), h("td", null, ""))),
  );
  fill($("viz-softmax"),
    vizHead([T.softmaxTitle(state.head), maskOffTag()], seqLegend()),
    h("div", { class: "viz-row" },
      h("div", null, grid, h("p", { class: "axis-note" }, T.rowsSum)),
      h("div", { class: "grow", style: { maxWidth: "440px" } },
        h("div", { class: "panel-title" }, T.whoListens),
        attentionLines(toks, P, i, { onFocus: setFocus }))),
    h("div", { style: { marginTop: "16px" } },
      h("div", { class: "panel-title" }, T.softmaxRow, tokChip(toks[i])),
      h("div", { class: "scroll-x" }, table),
      h("p", { class: "sub" }, T.softmaxSub)),
  );
}

function renderWeighted() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const hd = res.heads[state.head];
  const P = probsOf(hd);
  const i = state.focus;
  const js = [];
  for (let j = 0; j < n; j++) if (P[i][j] > 0) js.push(j);
  const weighted = js.map((j) => Float32Array.from(hd.v[j], (v) => v * P[i][j]));
  const z = new Float32Array(HD);
  for (const w of weighted) for (let d = 0; d < HD; d++) z[d] += w[d];
  const sc = robustScale(js.map((j) => hd.v[j]).concat([z]));
  const describe = (r, d) => {
    if (r < js.length) {
      const j = js[r];
      return T.wTip(pct(P[i][j], 1), tokTip(toks[j]), d, fmt(P[i][j], 3), fmt(hd.v[j][d], 3), fmt(weighted[r][d], 3));
    }
    const terms = js.map((j, r2) => ({ j, v: weighted[r2][d] })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 4);
    return T.zTip(d, fmt(z[d], 3), terms.map((t) => `${tokTip(toks[t.j])} ${fmt(t.v, 3)}`).join(", "));
  };
  fill($("viz-weighted"),
    vizHead([T.outputFor(state.head), tokChip(toks[i]), maskOffTag()], legend(sc)),
    heatRows([...weighted, z], {
      labels: [
        ...js.map((j) => h("span", { class: "tok-label" }, h("span", { class: "mono" }, pct(P[i][j], 1)), "×", tokChip(toks[j]))),
        h("b", null, "= z", h("sub", null, i), " (64)"),
      ],
      scale: sc,
      rowHeight: js.length > 16 ? 10 : 16,
      describe,
    }),
    h("p", { class: "sub" }, T.weightedSub),
  );
}

// An n × n attention map as a canvas, 1 px per cell; the masked triangle stays transparent.
function attnCanvas(P, n) {
  const cv = h("canvas", { width: n, height: n });
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(n, n);
  for (let r = 0; r < n; r++) {
    for (let j = 0; j <= r; j++) {
      const c = sequentialRGB(P[r][j]);
      img.data.set([c[0], c[1], c[2], 255], (r * n + j) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  cv.style.background = getComputedStyle(document.documentElement).getPropertyValue("--surface-2").trim();
  return cv;
}

function renderHeads(profiles) {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const cards = res.heads.map((hd, k) => {
    const cv = attnCanvas(hd.probs, n);
    const p = profiles[k];
    const tip = T.headTip(k, T.headDesc[p.label], { self: pct(p.self, 0), prev: pct(p.prev, 0), first: pct(p.first, 0), other: pct(p.other, 0) });
    const card = h("button", { class: "head-card", type: "button", "aria-pressed": String(k === state.head), onclick: () => setHead(k) },
      h("div", { class: "ttl" }, T.headN(k), h("span", null, T.headTag[p.label])),
      cv,
      h("div", { class: "profile" }, ["self", "prev", "first", "other"].map((key) => h("i", { class: `p-${key}`, style: { width: `${p[key] * 100}%` } }))));
    card.addEventListener("pointermove", (ev) => showTip(tip, ev));
    card.addEventListener("pointerleave", hideTip);
    return card;
  });
  const z = res.concat[i];
  const hdSel = state.head;
  fill($("viz-heads"),
    h("div", { class: "profile-legend" },
      h("span", null, h("i", { class: "p-self" }), T.legendSelf),
      h("span", null, h("i", { class: "p-prev" }), T.legendPrev),
      h("span", null, h("i", { class: "p-first" }), T.legendFirst),
      h("span", null, h("i", { class: "p-other" }), T.legendOther),
      h("span", { style: { color: "var(--muted)" } }, T.legendNote)),
    h("div", { class: "heads-grid" }, cards),
    h("div", { style: { marginTop: "18px" } },
      vizHead([T.concatFor, tokChip(toks[i])], legend(robustScale([z]))),
      heatRows([z], {
        labels: [h("span", null, "z", h("sub", null, i), " (768)")],
        scale: robustScale([z]),
        rowHeight: 22,
        boundaries: HD,
        segment: [hdSel * HD, (hdSel + 1) * HD],
        describe: (_r, d, v) => T.concatTip(Math.floor(d / HD), d % HD, fmt(v, 3)),
        onPick: (_r, d) => setHead(Math.floor(d / HD)),
      })),
  );
}

function renderProj() {
  const { res } = state;
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const trio = [res.x[i], res.attnOut[i], res.resid[i]];
  const sc = robustScale(trio);
  const [lx, la, lh] = T.projLabels;
  fill($("viz-proj"),
    vizHead([T.selectedToken, tokChip(toks[i])], legend(sc)),
    heatRows(trio, {
      labels: [
        h("span", null, lx, h("sub", null, i)),
        h("span", null, la, h("sub", null, i), "W", h("sub", null, "O"), " + b"),
        h("b", null, lh, h("sub", null, i)),
      ],
      scale: sc,
      rowHeight: 22,
      describe: (_r, d) => T.projTip(d, fmt(trio[0][d], 3), fmt(trio[1][d], 3), fmt(trio[2][d], 3)),
    }),
    h("div", { class: "stats" },
      h("span", null, h("b", null, fmt(norm(trio[0]), 2)), "‖x‖"),
      h("span", null, h("b", null, fmt(norm(trio[1]), 2)), T.attnNorm),
      h("span", null, h("b", null, fmt(norm(trio[2]), 2)), "‖h‖")),
    h("p", { class: "sub" }, T.outlierNote),
    h("div", { class: "panel-title", style: { marginTop: "16px" } }, T.allH(n)),
    heatRows(res.resid, {
      labels: toks.map((t) => tokChip(t)),
      scale: robustScale(res.resid),
      describe: (r, d, v) => T.residTip(tokTip(toks[r]), d, fmt(res.x[r][d], 3), fmt(res.attnOut[r][d], 3), fmt(v, 3)),
    }),
  );
}

// ═════════════ 5. MLP ═════════════
const MLP_IDS = ["viz-ln2", "viz-fc", "viz-gelu", "viz-mlp-proj"];

function mlpPlaceholder(box) {
  if (!state.res || weightsError) return placeholder(box);
  box.replaceChildren();
  if (mlpError) {
    box.append(h("div", { class: "placeholder error" }, T.phError(mlpError.message),
      h("button", { class: "btn", type: "button", onclick: () => loadMlp() }, T.retry)));
  } else {
    box.append(h("div", { class: "placeholder" }, h("span", { class: "spinner" }), T.mlpLoading));
  }
}

function renderMlp() {
  const mlp = state.res?.mlp;
  if (!mlp) return MLP_IDS.forEach((id) => mlpPlaceholder($(id)));
  const i = state.focus;
  lnPanel($("viz-ln2"), state.res.resid[i], mlp.ln2[i], M.ln2W, M.ln2B, "h");
  renderFc();
  renderGelu();
  renderMlpProj();
}

function renderFc() {
  const { mlp } = state.res;
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const a = mlp.pre[i];
  let pos = 0;
  for (const v of a) if (v > 0) pos++;
  const shape = (name, dims, sub) => h("div", { class: "shape" }, name, h("small", null, dims), sub ? h("small", null, sub) : null);
  fill($("viz-fc"),
    h("div", { class: "shapes" },
      shape("Ĥ", `${n} × 768`),
      h("span", { class: "op" }, "·"),
      shape("W₁", "768 × 3072", "c_fc"),
      h("span", { class: "op" }, "+ b₁ ="),
      shape("A", `${n} × 3072`)),
    vizHead(T.preActs(n), legend(robustScale(mlp.pre))),
    heatRows(mlp.pre, {
      labels: toks.map((t) => tokChip(t)),
      scale: robustScale(mlp.pre),
      rowHeight: n > 16 ? 8 : n > 10 ? 11 : 14,
      describe: (r, k, v) => T.fcTip(tokTip(toks[r]), k, fmt(v, 3)),
    }),
    h("div", { class: "stats" },
      h("span", null, h("b", null, int(pos)), T.positiveOf(tokChip(toks[i]))),
      h("span", null, h("b", null, fmt(Math.max(...a), 2)), T.maxAct),
      h("span", null, h("b", null, fmt(Math.min(...a), 2)), T.minAct)),
  );
}

// GELU and ReLU curves with the selected token's 3,072 neurons as dots on the GELU curve.
function geluPlot(a) {
  const Wd = 560;
  const Ht = 240;
  const [x0, x1, y0, y1] = [-5, 5, -0.6, 5];
  const px = (x) => 36 + ((x - x0) / (x1 - x0)) * (Wd - 46);
  const py = (y) => 10 + (1 - (y - y0) / (y1 - y0)) * (Ht - 30);
  const curve = (f) => Array.from({ length: 201 }, (_, k) => {
    const x = x0 + (k / 200) * (x1 - x0);
    return `${px(x).toFixed(1)},${py(Math.min(y1, f(x))).toFixed(1)}`;
  }).join(" ");
  const svg = s("svg", { class: "gelu-svg", viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": "GELU" });
  svg.append(
    s("line", { class: "axis", x1: px(x0), x2: px(x1), y1: py(0), y2: py(0) }),
    s("line", { class: "axis", x1: px(0), x2: px(0), y1: py(y0), y2: py(y1) }),
    ...[-4, -2, 2, 4].map((v) => s("text", { class: "ax", x: px(v), y: py(0) + 13, "text-anchor": "middle" }, fmt(v, 0))),
    ...[2, 4].map((v) => s("text", { class: "ax", x: px(0) - 5, y: py(v) + 3, "text-anchor": "end" }, fmt(v, 0))),
    s("polyline", { class: "relu", points: curve((x) => Math.max(0, x)) }),
  );
  const dots = s("g", { class: "dots" });
  for (const v of a) {
    const x = Math.max(x0, Math.min(x1, v));
    dots.append(s("circle", { cx: px(x).toFixed(1), cy: py(Math.min(y1, gelu(x))).toFixed(1), r: 2.2 }));
  }
  svg.append(dots, s("polyline", { class: "gelu", points: curve(gelu) }));
  svg.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect();
    const x = x0 + ((((ev.clientX - r.left) / r.width) * Wd - 36) / (Wd - 46)) * (x1 - x0);
    if (x < x0 || x > x1) return hideTip();
    showTip(T.geluTip(fmt(x, 2), fmt(gelu(x), 3), fmt(Math.max(0, x), 2)), ev);
  });
  svg.addEventListener("pointerleave", hideTip);
  return svg;
}

function renderGelu() {
  const { mlp } = state.res;
  const toks = state.tokens;
  const i = state.focus;
  const a = mlp.pre[i];
  const g = mlp.act[i];
  let on = 0;
  let dip = 0;
  for (let k = 0; k < D_FF; k++) {
    if (g[k] > 0.5) on++;
    else if (a[k] < 0 && g[k] < -0.02) dip++;
  }
  const top = topK(g, 6);
  const all = mlp.act;
  const sc = robustScale(all);
  fill($("viz-gelu"),
    vizHead([T.neuronsOf, tokChip(toks[i])],
      h("div", { class: "line-legend" },
        h("span", null, h("i", { class: "sw-gelu" }), "GELU"),
        h("span", null, h("i", { class: "sw-relu" }), "ReLU"),
        h("span", null, h("i", { class: "sw-dot" }), T.oneNeuron))),
    h("div", { class: "viz-row" },
      h("div", { class: "grow", style: { maxWidth: "580px" } }, geluPlot(a)),
      h("div", { style: { flex: "1 1 260px" } },
        h("div", { class: "stats", style: { marginTop: 0, flexDirection: "column", gap: "6px" } },
          h("span", null, h("b", null, int(on)), T.neuronsOn),
          h("span", null, h("b", null, int(dip)), T.neuronsDip),
          h("span", null, h("b", null, int(D_FF - on - dip)), T.neuronsOff)),
        h("p", { class: "sub" }, T.geluSub))),
    h("div", { class: "panel-title", style: { marginTop: "16px" } }, T.topNeurons),
    h("div", { class: "neuron-list" },
      top.map((k) => h("div", { class: "neuron" },
        h("span", { class: "mono" }, T.neuron(k)),
        h("div", { class: "tok-row tight" },
          toks.map((t, r) => {
            const v = all[r][k];
            const c = divergingRGB(v, sc);
            const chip = h("span", { class: `nchip${isDark(c) ? " light" : ""}`, "data-tok": r, style: { background: `rgb(${c[0] | 0} ${c[1] | 0} ${c[2] | 0})` } }, tokText(t.text));
            chip.addEventListener("pointermove", (ev) => showTip(T.neuronTip(tokTip(t), k, fmt(mlp.pre[r][k], 3), fmt(v, 3)), ev));
            chip.addEventListener("pointerleave", hideTip);
            return chip;
          }))))),
    h("p", { class: "sub" }, T.topNeuronsSub),
  );
}

function renderMlpProj() {
  const { res } = state;
  const { mlp } = res;
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const trio = [res.resid[i], mlp.out[i], mlp.block[i]];
  const sc = robustScale(trio);
  const [lh, lm, ly] = T.mlpLabels;
  fill($("viz-mlp-proj"),
    vizHead([T.selectedToken, tokChip(toks[i])], legend(sc)),
    heatRows(trio, {
      labels: [
        h("span", null, lh, h("sub", null, i)),
        h("span", null, lm, h("sub", null, i)),
        h("b", null, ly, h("sub", null, i)),
      ],
      scale: sc,
      rowHeight: 22,
      describe: (_r, d) => T.mlpProjTip(d, fmt(trio[0][d], 3), fmt(trio[1][d], 3), fmt(trio[2][d], 3)),
    }),
    h("div", { class: "stats" },
      h("span", null, h("b", null, fmt(norm(trio[0]), 2)), "‖h‖"),
      h("span", null, h("b", null, fmt(norm(trio[1]), 2)), T.mlpNorm),
      h("span", null, h("b", null, fmt(norm(trio[2]), 2)), "‖y‖")),
    h("div", { class: "panel-title", style: { marginTop: "16px" } }, T.allY(n)),
    heatRows(mlp.block, {
      labels: toks.map((t) => tokChip(t)),
      scale: robustScale(mlp.block),
      describe: (r, d, v) => T.yTip(tokTip(toks[r]), d, fmt(res.resid[r][d], 3), fmt(mlp.out[r][d], 3), fmt(v, 3)),
    }),
  );
}

// ═════════════ 6. The stack ═════════════
// compact: a one-line version for the later sections, so the long explanation appears once (6.2).
function gate(box, compact = false) {
  box.replaceChildren();
  if (!state.res || weightsError) return placeholder(box);
  if (FULL) {
    box.append(h("div", { class: "placeholder" }, h("span", { class: "spinner" }), T.computingDeep));
    return;
  }
  if (full.status === "loading") {
    box.append(h("div", { class: "gate" },
      h("div", { class: "gate-progress" }, h("span")),
      h("div", { class: "gate-progress-text" }, T.gateLoading("0.0", mb(full.total)))));
    return;
  }
  const bytes = st?.header ? fullModelBytes(st) : 4.7e8;
  const lowMem = navigator.deviceMemory && navigator.deviceMemory < 4;
  box.append(h("div", { class: `gate${compact ? " compact" : ""}` },
    h("p", null, compact ? T.gateShort : T.gateText(mb(bytes))),
    full.status === "error" ? h("p", { class: "placeholder error" }, T.phError(full.error.message)) : null,
    lowMem ? h("p", { class: "sub" }, T.gateLowMem) : null,
    h("button", { class: "btn primary", type: "button", onclick: () => loadFull() }, full.status === "error" ? T.retry : T.gateBtn(mb(bytes)))));
}

function renderStack() {
  renderBlock();
  renderStream();
  const deep = state.deep;
  if (!deep) return ["viz-layers", "viz-lens"].forEach((id) => gate($(id), true));
  renderLayers();
  renderLens();
}

function renderBlock() {
  const box = $("viz-block");
  const { res } = state;
  if (!res) return placeholder(box);
  const i = state.focus;
  const pre = state.blockView === "pre";
  const m = res.mlp;
  const nv = (v) => (pre && v ? fmt(norm(v), 1) : "");
  const btn = (key, label) =>
    h("button", { type: "button", "aria-pressed": String(state.blockView === key), onclick: () => ((state.blockView = key), renderBlock()) }, label);
  // Nodes along the stream (y = 44) and on the branch below (y = 118).
  const SY = 44;
  const BY = 118;
  const nodes = pre
    ? [
        { x: 60, y: BY, label: "LN₁", v: res.ln[i].out },
        { x: 170, y: BY, label: T.attnBox, v: res.attnOut[i], cls: "attn" },
        { x: 250, y: SY, add: true, v: res.resid[i] },
        { x: 340, y: BY, label: "LN₂", v: m?.ln2[i].out },
        { x: 450, y: BY, label: "MLP", v: m?.out[i], cls: "mlp" },
        { x: 530, y: SY, add: true, v: m?.block[i] },
      ]
    : [
        { x: 120, y: BY, label: T.attnBox, cls: "attn" },
        { x: 210, y: SY, add: true },
        { x: 280, y: SY, label: "LN" },
        { x: 410, y: BY, label: "FFN", cls: "mlp" },
        { x: 500, y: SY, add: true },
        { x: 570, y: SY, label: "LN" },
      ];
  const Wd = 640;
  const svg = s("svg", { class: "blk-svg", viewBox: `0 0 ${Wd} 160`, role: "img", "aria-label": pre ? T.preLN : T.postLN });
  svg.append(s("defs", null, s("marker", { id: "blk-arrow", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto" },
    s("path", { d: "M0,0 L8,4 L0,8 z" }))));
  const line = (pts) => svg.append(s("polyline", { class: "flow", points: pts.map((p) => p.join(",")).join(" "), "marker-end": "url(#blk-arrow)" }));
  // the stream itself
  const stops = [14, ...nodes.filter((n) => n.y === SY).map((n) => n.x), Wd - 20];
  for (let k = 0; k + 1 < stops.length; k++) line([[stops[k] + (k ? 14 : 0), SY], [stops[k + 1] - 14, SY]]);
  // branches: tap the stream, run the boxes, come back into the ⊕
  const adds = nodes.filter((n) => n.add);
  let prevStop = 14;
  for (const add of adds) {
    const branch = nodes.filter((n) => n.y === BY && n.x < add.x && n.x > prevStop);
    const tap = branch[0].x - 44;
    line([[tap, SY], [tap, BY], [branch[0].x - 36, BY]]);
    for (let k = 0; k + 1 < branch.length; k++) line([[branch[k].x + 36, BY], [branch[k + 1].x - 36, BY]]);
    line([[branch[branch.length - 1].x + 36, BY], [add.x, BY], [add.x, SY + 13]]);
    prevStop = add.x;
  }
  for (const n of nodes) {
    if (n.add) {
      svg.append(s("circle", { class: "add", cx: n.x, cy: n.y, r: 12 }), s("text", { class: "add-t", x: n.x, y: n.y + 5, "text-anchor": "middle" }, "+"));
    } else {
      svg.append(s("rect", { class: `box ${n.cls || ""}`, x: n.x - 36, y: n.y - 15, width: 72, height: 30, rx: 7 }),
        s("text", { class: "box-t", x: n.x, y: n.y + 4, "text-anchor": "middle" }, n.label));
    }
    const v = nv(n.v);
    if (v) svg.append(s("text", { class: "norm-t", x: n.x, y: n.y + (n.add ? -18 : 30), "text-anchor": "middle" }, `‖·‖ ${v}`));
  }
  svg.append(
    s("text", { class: "io-t", x: 4, y: SY - 12 }, pre ? `x  ${nv(res.x[i])}` : "x"),
    s("text", { class: "io-t", x: Wd - 4, y: SY - 12, "text-anchor": "end" }, pre ? `y  ${nv(m?.block[i])}` : "y"),
  );
  const formula = pre
    ? "h = x + \\mathrm{Attn}(\\mathrm{LN}_1(x)),\\quad y = h + \\mathrm{MLP}(\\mathrm{LN}_2(h))"
    : "h = \\mathrm{LN}(x + \\mathrm{Attn}(x)),\\quad y = \\mathrm{LN}(h + \\mathrm{FFN}(h))";
  fill(box,
    vizHead(pre ? [T.selectedToken, tokChip(state.tokens[i])] : T.postLNTitle,
      h("span", { class: "seg-toggle" }, btn("pre", T.preLN), btn("post", T.postLN))),
    h("div", { class: "scroll-x" }, svg),
    h("div", { class: "formula" }, tex(formula)),
    h("p", { class: "sub" }, pre ? T.preLNSub : T.postLNSub),
  );
}

function tex(src) {
  const el = h("span", { class: "tex" }, src);
  if (window.katex) {
    try {
      window.katex.render(src, el, { throwOnError: false, displayMode: true });
    } catch {
      /* plain-text fallback */
    }
  }
  return el;
}

function renderStream() {
  const box = $("viz-stream");
  const { res } = state;
  if (!res) return placeholder(box);
  if (!res.mlp) return mlpPlaceholder(box);
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const deep = state.deep;
  const others = (get) => {
    const js = [];
    for (let j = 1; j < n; j++) if (j !== i) js.push(norm(get(j)));
    return js.length ? js.reduce((a, b) => a + b, 0) / js.length : 0;
  };
  if (!deep) {
    const stages = [(j) => res.x[j], (j) => res.resid[j], (j) => res.mlp.block[j]];
    fill(box,
      h("div", { class: "panel-title" }, T.streamTitle, " · ", tokChip(toks[i])),
      lineChart([
        { label: T.normSel, values: stages.map((g) => norm(g(i))) },
        ...(n > 2 ? [{ label: T.normOthers, values: stages.map(others) }] : []),
      ], { positive: true, points: true, ticks: true, digits: 1, height: 150, xLabel: (k) => T.stage3[k], tipLabel: (k) => T.stage3[k] }),
      h("div", { style: { marginTop: "14px" } }));
    const g = h("div");
    box.append(g);
    gate(g);
    return;
  }
  // 25 points: embedding, then after attention / after MLP of each block.
  const states = [(j) => deep.hidden[0][j]];
  for (let l = 0; l < N_LAYER; l++) states.push((j) => deep.layers[l].mid[j], (j) => deep.layers[l].out[j]);
  const tip = (k) => (k === 0 ? T.lensEmb : T.afterSub(Math.ceil(k / 2), k % 2 === 1));
  fill(box,
    h("div", { class: "panel-title" }, T.streamTitle, " · ", tokChip(toks[i])),
    lineChart([
      { label: T.normSel, values: states.map((g) => norm(g(i))) },
      ...(n > 2 ? [{ label: T.normOthers, values: states.map(others) }] : []),
    ], { positive: true, digits: 1, height: 170, xLabel: (k) => (k === 0 ? T.lensEmb : T.blockN(N_LAYER)), tipLabel: tip, highlight: -1 }),
    h("p", { class: "sub" }, T.streamSub),
    h("div", { class: "panel-title", style: { marginTop: "16px" } }, T.updTitle, " · ", tokChip(toks[i])),
    lineChart([
      { label: T.updAttn, values: deep.layers.map((b) => norm(b.attnOut[i])) },
      { label: T.updMlp, values: deep.layers.map((b) => norm(b.mlpOut[i])) },
    ], { positive: true, points: true, ticks: true, digits: 1, height: 150, xLabel: (l) => String(l + 1), tipLabel: (l) => T.blockN(l + 1) }),
    h("p", { class: "sub" }, T.updSub),
  );
}

// Average attention from a repeated token to the token that followed its previous occurrence.
function inductionScore(P, ids) {
  let sum = 0;
  let cnt = 0;
  for (let i = 2; i < ids.length; i++) {
    for (let k = i - 1; k >= 0; k--) {
      if (ids[k] !== ids[i]) continue;
      if (k + 1 < i) {
        sum += P[i][k + 1];
        cnt++;
      }
      break;
    }
  }
  return { score: cnt ? sum / cnt : 0, cnt };
}

function renderLayers() {
  const deep = state.deep;
  const toks = state.tokens;
  const n = toks.length;
  const ids = toks.map((t) => t.id);
  let best = null;
  const rows = deep.layers.map((b, l) =>
    h("div", { class: "layer-row" },
      h("span", { class: "layer-lbl" }, T.layerN(l + 1)),
      b.probs.map((P, hd) => {
        const prof = headProfile(P);
        const ind = inductionScore(P, ids);
        const isInd = ind.cnt >= 2 && ind.score > 0.3;
        if (ind.cnt >= 2 && (!best || ind.score > best.score)) best = { l, hd, score: ind.score };
        const cv = attnCanvas(P, n);
        const cell = h("div", { class: `mini-head${isInd ? " ind" : ""}` }, cv);
        const tip = T.layersTip(l + 1, hd, isInd ? T.inductionDesc : T.headDesc[prof.label], ind.cnt ? pct(ind.score, 0) : null);
        cell.addEventListener("pointermove", (ev) => showTip(tip, ev));
        cell.addEventListener("pointerleave", hideTip);
        return cell;
      })));
  fill($("viz-layers"),
    h("div", { class: "layers-grid" },
      h("div", { class: "layer-row head-hdr" }, h("span"), Array.from({ length: CFG.nHead }, (_, hd) => h("span", null, hd))),
      rows),
    h("p", { class: "sub" },
      best ? T.inductionBest(best.l + 1, best.hd, pct(best.score, 0)) : T.noRepeat,
      " ", T.layersSub),
  );
}

// ───────────── vocabulary tokens (not part of the input) ─────────────
function vocabText(id) {
  return tokenizer.displayToken(tokenizer.decoder.get(id)).text;
}
function vocabChip(id, p = null) {
  const style = p == null ? null : { background: `color-mix(in srgb, rgb(var(--c-seq)) ${Math.round(Math.min(1, p) * 70)}%, var(--surface))` };
  return h("span", { class: `vtok${p != null && p > 0.45 ? " strong" : ""}`, style, title: `id ${id}` }, tokText(vocabText(id)));
}

function lensOrSpinner(box) {
  const lens = state.deep.lens.get(state.focus);
  if (lens) return lens;
  ensureLens(state.focus);
  fill(box, h("div", { class: "placeholder" }, h("span", { class: "spinner" }), T.computingLens));
  return null;
}

function renderLens() {
  const box = $("viz-lens");
  const lens = lensOrSpinner(box);
  if (!lens) return;
  const toks = state.tokens;
  const i = state.focus;
  const tcol = lens.next != null ? T.lensActual(vocabChip(lens.next)) : T.lensFinal(vocabChip(lens.finalTop));
  fill(box,
    vizHead([T.lensFor, tokChip(toks[i]), T.lensPredicts]),
    h("div", { class: "scroll-x" },
      h("table", { class: "sm-table lens-table" },
        h("thead", null, h("tr", null, h("th", null, T.lensAfter), h("th", null, T.lensTop5), h("th", null, tcol))),
        h("tbody", null, lens.rows.map((r, l) =>
          h("tr", null,
            h("td", null, l === 0 ? T.lensEmb : T.blockN(l)),
            h("td", null, h("div", { class: "tok-row tight" },
              r.top.map((v, k) => h("span", { class: "lens-cell" }, vocabChip(v, r.p[k]), h("small", null, pct(r.p[k], 0)))))),
            h("td", null, h("div", { class: "lens-bar" },
              h("i", { style: { width: `${(lens.next != null ? r.pNext : r.pFinal) * 100}%` } }),
              h("span", null, pct(lens.next != null ? r.pNext : r.pFinal, 1))))))))),
    h("p", { class: "sub" }, lens.next != null ? T.lensSubActual : T.lensSubFinal),
  );
}

// ═════════════ 7. Output ═════════════
function renderOutput() {
  const ids = ["viz-logits", "viz-sample"];
  if (!state.deep) return ids.forEach((id) => gate($(id), true));
  const lens = lensOrSpinner($("viz-logits"));
  if (!lens) return fill($("viz-sample"), h("div", { class: "placeholder" }, h("span", { class: "spinner" }), T.computingLens));
  renderLogits(lens);
  renderSample(lens);
}

function renderLogits(lens) {
  const toks = state.tokens;
  const i = state.focus;
  const z = lens.final;
  const top = topK(z, 12);
  let mean = 0;
  for (const v of z) mean += v;
  mean /= z.length;
  const self = toks[i].id;
  let rank = 1;
  for (const v of z) if (v > z[self]) rank++;
  const lo = Math.min(mean, ...top.map((v) => z[v]));
  const hi = z[top[0]];
  const shape = (name, dims, sub) => h("div", { class: "shape" }, name, h("small", null, dims), sub ? h("small", null, sub) : null);
  fill($("viz-logits"),
    h("div", { class: "shapes" },
      shape(h("span", null, "x", h("sup", null, "(13)"), h("sub", null, i)), "768"),
      h("span", { class: "op" }, "→ LN_f →"),
      shape("·  W_Eᵀ", "768 × 50,257", "wte (tied)"),
      h("span", { class: "op" }, "="),
      shape("z", "50,257")),
    vizHead([T.logitsFor, tokChip(toks[i])]),
    h("table", { class: "sm-table vocab-table" },
      h("thead", null, h("tr", null, T.logitCols.map((c) => h("th", null, c)))),
      h("tbody", null, top.map((v, k) =>
        h("tr", null,
          h("td", null, k + 1),
          h("td", null, vocabChip(v)),
          h("td", null, v),
          h("td", null, fmt(z[v], 2)),
          h("td", { class: "barcell" }, h("div", { class: "wbar", style: { width: `${((z[v] - lo) / (hi - lo || 1)) * 100}%` } })))))),
    h("div", { class: "stats" },
      h("span", null, h("b", null, fmt(hi, 1)), T.maxLogit),
      h("span", null, h("b", null, fmt(mean, 1)), T.meanLogit),
      h("span", null, h("b", null, int(rank)), T.selfRank(tokChip(toks[i]), fmt(z[self], 1)))),
    h("p", { class: "sub" }, T.logitsSub),
  );
}

function appendToken(id) {
  const bytes = tokenizer.tokenBytes(tokenizer.decoder.get(id));
  const text = (input.value + new TextDecoder().decode(new Uint8Array(bytes))).slice(0, Number(input.maxLength) || 240);
  setText(text);
}

function renderSample(lens) {
  const toks = state.tokens;
  const n = toks.length;
  const i = state.focus;
  const p = softmaxT(lens.final, state.temp);
  const top = topK(p, 10);
  let H = 0;
  for (const v of p) if (v > 0) H -= v * Math.log2(v);
  const slider = h("input", { type: "range", min: 0.1, max: 2, step: 0.05, value: state.temp, "aria-label": T.temperature });
  slider.addEventListener("input", () => {
    state.temp = Number(slider.value);
    renderSample(lens);
    $("viz-sample").querySelector("input[type=range]")?.focus();
  });
  const sample = () => {
    let r = Math.random();
    for (let v = 0; v < p.length; v++) {
      r -= p[v];
      if (r <= 0) return appendToken(v);
    }
    appendToken(top[0]);
  };
  const isLast = i === n - 1 && !state.truncated;
  let actual = null;
  if (lens.next != null) {
    let rank = 1;
    for (const v of p) if (v > p[lens.next]) rank++;
    actual = h("div", { class: "callout" }, T.actualNext(tokChip(toks[i + 1]), h("b", null, pct(p[lens.next], 1)), int(rank)));
  }
  fill($("viz-sample"),
    h("div", { class: "bpe-controls" },
      h("label", { class: "toggle" }, T.temperature, " ", h("b", { class: "mono" }, `T = ${state.temp.toFixed(2)}`)), slider,
      h("span", { class: "sub", style: { margin: 0 } }, T.entropy(fmt(H, 2)))),
    vizHead([T.probsFor, tokChip(toks[i])]),
    h("table", { class: "sm-table vocab-table" },
      h("thead", null, h("tr", null, T.probCols.map((c) => h("th", null, c)))),
      h("tbody", null, top.map((v, k) =>
        h("tr", null,
          h("td", null, k + 1),
          h("td", null, vocabChip(v)),
          h("td", null, pct(p[v], 2)),
          h("td", { class: "barcell" }, h("div", { class: "wbar", style: { width: `${p[v] * 100}%` } })))))),
    isLast
      ? h("div", { class: "bpe-controls", style: { marginTop: "12px" } },
          h("button", { class: "btn primary", type: "button", onclick: () => appendToken(top[0]) }, T.btnGreedy(vocabText(top[0]))),
          h("button", { class: "btn", type: "button", onclick: sample }, T.btnSample))
      : actual,
    h("p", { class: "sub" }, state.truncated ? T.truncatedNote(MAX_TOKENS) : isLast ? T.sampleSub : T.onlyLast),
  );
}

// ───────────── 3.2: token vs. token + position, projected onto a plane (PCA) ─────────────
// Top-2 principal components of the 2n vectors {e_i, x_i}, by power iteration.
function pca2(vecs) {
  const m = vecs.length;
  const mean = new Float64Array(D);
  for (const v of vecs) for (let d = 0; d < D; d++) mean[d] += v[d] / m;
  const X = vecs.map((v) => Float64Array.from(v, (a, d) => a - mean[d]));
  let total = 0;
  for (const r of X) total += dot(r, r);
  const comps = [];
  const vars = [];
  for (let c = 0; c < 2; c++) {
    let u = Float64Array.from({ length: D }, (_, d) => Math.sin(d * 12.9898 + c * 78.233));
    for (let it = 0; it < 80; it++) {
      const next = new Float64Array(D);
      for (const r of X) {
        const a = dot(r, u);
        for (let d = 0; d < D; d++) next[d] += a * r[d];
      }
      for (const p of comps) {
        const a = dot(next, p);
        for (let d = 0; d < D; d++) next[d] -= a * p[d];
      }
      const len = Math.sqrt(dot(next, next)) || 1;
      u = next.map((v) => v / len);
    }
    comps.push(u);
    vars.push(X.reduce((s2, r) => s2 + dot(r, u) ** 2, 0) / (total || 1));
  }
  return { pts: X.map((r) => [dot(r, comps[0]), dot(r, comps[1])]), explained: vars[0] + vars[1] };
}

// One scatter panel: the vectors projected onto their own top-2 principal components.
function pcaPanel(vecs, toks, { path = false, tip }) {
  const n = vecs.length;
  const { pts, explained } = pca2(vecs);
  const Wd = 340;
  const Ht = 250;
  const pad = 18;
  let [xmin, xmax, ymin, ymax] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const [a, b] of pts) {
    xmin = Math.min(xmin, a); xmax = Math.max(xmax, a);
    ymin = Math.min(ymin, b); ymax = Math.max(ymax, b);
  }
  const px = (a) => pad + ((a - xmin) / (xmax - xmin || 1)) * (Wd - 2 * pad - 70);
  const py = (b) => pad + (1 - (b - ymin) / (ymax - ymin || 1)) * (Ht - 2 * pad);
  const svg = s("svg", { class: "pca-svg", viewBox: `0 0 ${Wd} ${Ht}`, role: "img", "aria-label": T.pcaTitle });
  if (path) svg.append(s("polyline", { class: "pca-path", points: pts.map(([a, b]) => `${px(a).toFixed(1)},${py(b).toFixed(1)}`).join(" ") }));
  for (let i = 0; i < n; i++) {
    const [a, b] = pts[i];
    const g = s("g", { "data-tok": i });
    g.append(
      s("circle", { class: "pca-x", cx: px(a), cy: py(b), r: 5.5, style: `fill: var(--tok${i % 10})` }),
      s("text", { class: "pca-t", x: px(a) + 8, y: py(b) + 4 }, `${tokPlain(toks[i].text).slice(0, 12)}${path ? ` @${i}` : ""}`),
    );
    g.addEventListener("pointermove", (ev) => showTip(tip(i), ev));
    g.addEventListener("pointerleave", hideTip);
    svg.append(g);
  }
  return { svg, explained };
}

function pcaPlot(res, toks) {
  const tip = (i) => T.pcaTip(tokTip(toks[i]), i, fmt(cosine(res.tokEmb[i], res.x[i]), 3));
  const e = pcaPanel(res.tokEmb, toks, { tip });
  const x = pcaPanel(res.x, toks, { path: true, tip });
  return h("div", { style: { marginTop: "18px" } },
    h("div", { class: "panel-title" }, T.pcaTitle),
    h("div", { class: "viz-row" },
      h("div", { class: "grow" }, h("div", { class: "sub", style: { margin: "0 0 4px" } }, T.pcaE, ` · ${pct(e.explained, 0)}`), e.svg),
      h("div", { class: "grow" }, h("div", { class: "sub", style: { margin: "0 0 4px" } }, T.pcaX, ` · ${pct(x.explained, 0)}`), x.svg)),
    h("p", { class: "sub" }, T.pcaSub));
}
