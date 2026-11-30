// Runs the explainer's own tokenizer + model code in Node and prints the results as JSON.
// Used by verify.py. Usage: node dump_js.mjs '<json {"tok": [...], "model": [...], "full": bool}>'
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const { GPT2Tokenizer } = await import(`${root}js/tokenizer.js`);
const { RemoteSafetensors, loadStaticWeights, EmbeddingRows, loadMlp0, loadFullModel } = await import(`${root}js/weights.js`);
const { forward, mlpForward, blockForward, finalNorm, logits } = await import(`${root}js/model.js`);

const input = JSON.parse(process.argv[2]);
const tok = new GPT2Tokenizer(
  JSON.parse(fs.readFileSync(`${root}assets/gpt2/vocab.json`, "utf8")),
  fs.readFileSync(`${root}assets/gpt2/merges.txt`, "utf8"),
);
const out = { tok: input.tok.map((t) => tok.encode(t).ids), model: [] };
const st = new RemoteSafetensors();
const W = await loadStaticWeights(st);
const M = await loadMlp0(st);
const FULL = input.full ? await loadFullModel(st, W, M) : null;
const emb = new EmbeddingRows(st);
const rows = (a) => a.map((v) => Array.from(v));
for (const text of input.model) {
  const { ids } = tok.encode(text);
  const r = forward(await emb.get(ids), W);
  const mlp = mlpForward(r.resid, M);
  // The lean block used for the 12-layer stack, run on layer 0, must match the detailed path.
  const lean = blockForward(r.x, { ln1W: W.lnW, ln1B: W.lnB, attnW: W.attnW, attnB: W.attnB, projW: W.projW, projB: W.projB, ...M });
  const item = { ids, x: rows(r.x), probs: r.heads.map((h) => rows(h.probs)), attnOut: rows(r.attnOut), mlpOut: rows(mlp.out), block0: rows(mlp.block), lean0: rows(lean.out) };
  if (FULL) {
    let x = r.x;
    item.hidden = [];
    for (const L of FULL.layers) {
      x = blockForward(x, L).out;
      item.hidden.push(rows(x));
    }
    item.lastLogits = Array.from(logits(finalNorm(x[x.length - 1], FULL.lnfW, FULL.lnfB), FULL.wte));
  }
  out.model.push(item);
}
process.stdout.write(JSON.stringify(out));
