// GPT-2 small: embeddings, the first block in full detail (attention + MLP), a lean
// version of the block for the 12-layer stack, and the output head, with every
// intermediate kept. Mirrors GPT2Model.forward and GPT2Attention in
// src/transformers/models/gpt2/modeling_gpt2.py (eager attention path).

export const CFG = {
  nEmbd: 768,
  nHead: 12,
  headDim: 64,
  nVocab: 50257,
  nCtx: 1024,
  eps: 1e-5,
};

const D = CFG.nEmbd;

// y = x·W + b with W stored [in, out] row-major (GPT-2 "Conv1D" layout).
function linear(x, W, b, outDim) {
  const y = new Float32Array(outDim);
  y.set(b);
  for (let d = 0; d < x.length; d++) {
    const xd = x[d];
    if (xd === 0) continue;
    const off = d * outDim;
    for (let j = 0; j < outDim; j++) y[j] += xd * W[off + j];
  }
  return y;
}

function layerNorm(x, gamma, beta) {
  let mean = 0;
  for (let d = 0; d < D; d++) mean += x[d];
  mean /= D;
  let variance = 0;
  for (let d = 0; d < D; d++) variance += (x[d] - mean) ** 2;
  variance /= D; // biased, like torch.nn.LayerNorm
  const std = Math.sqrt(variance + CFG.eps);
  const norm = new Float32Array(D);
  const out = new Float32Array(D);
  for (let d = 0; d < D; d++) {
    norm[d] = (x[d] - mean) / std;
    out[d] = norm[d] * gamma[d] + beta[d];
  }
  return { mean, std, norm, out };
}

export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function cosine(a, b) {
  return dot(a, b) / (Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b)) || 1);
}

function softmaxRow(row, upto) {
  // Positions > upto are masked (−∞) and get probability 0.
  const p = new Float64Array(row.length);
  let max = -Infinity;
  for (let j = 0; j <= upto; j++) max = Math.max(max, row[j]);
  let sum = 0;
  for (let j = 0; j <= upto; j++) {
    p[j] = Math.exp(row[j] - max);
    sum += p[j];
  }
  for (let j = 0; j <= upto; j++) p[j] /= sum;
  return p;
}

// Sinusoidal encoding from "Attention Is All You Need" (shown for comparison only;
// GPT-2 itself uses the learned table wpe).
export function sinusoidal(pos, d = D) {
  const v = new Float32Array(d);
  for (let i = 0; i < d; i += 2) {
    const angle = pos / Math.pow(10000, i / d);
    v[i] = Math.sin(angle);
    if (i + 1 < d) v[i + 1] = Math.cos(angle);
  }
  return v;
}

// tokEmb: array of Float32Array(768) rows of wte for each token.
// W: { lnW, lnB, attnW, attnB, projW, projB, wpe }.
export function forward(tokEmb, W) {
  const n = tokEmb.length;
  const { nHead, headDim } = CFG;
  const posEmb = [];
  const x = [];
  for (let i = 0; i < n; i++) {
    const p = W.wpe.subarray(i * D, (i + 1) * D);
    posEmb.push(p);
    const xi = new Float32Array(D);
    for (let d = 0; d < D; d++) xi[d] = tokEmb[i][d] + p[d];
    x.push(xi);
  }

  const ln = x.map((xi) => layerNorm(xi, W.lnW, W.lnB));

  // One matmul for all three projections, then split into Q | K | V.
  const q = [];
  const k = [];
  const v = [];
  for (let i = 0; i < n; i++) {
    const qkv = linear(ln[i].out, W.attnW, W.attnB, 3 * D);
    q.push(qkv.subarray(0, D));
    k.push(qkv.subarray(D, 2 * D));
    v.push(qkv.subarray(2 * D, 3 * D));
  }

  const scale = Math.sqrt(headDim);
  const heads = [];
  for (let h = 0; h < nHead; h++) {
    const lo = h * headDim;
    const hi = lo + headDim;
    const qh = q.map((r) => r.subarray(lo, hi));
    const kh = k.map((r) => r.subarray(lo, hi));
    const vh = v.map((r) => r.subarray(lo, hi));
    const scores = qh.map((qi) => Float64Array.from(kh, (kj) => dot(qi, kj)));
    const scaled = scores.map((row) => row.map((s) => s / scale));
    const probs = scaled.map((row, i) => softmaxRow(row, i));
    const probsNoMask = scaled.map((row) => softmaxRow(row, n - 1));
    const out = probs.map((row) => {
      const z = new Float32Array(headDim);
      for (let j = 0; j < n; j++) {
        if (!row[j]) continue;
        for (let d = 0; d < headDim; d++) z[d] += row[j] * vh[j][d];
      }
      return z;
    });
    heads.push({ q: qh, k: kh, v: vh, scores, scaled, probs, probsNoMask, out });
  }

  const concat = [];
  const attnOut = [];
  const resid = [];
  for (let i = 0; i < n; i++) {
    const c = new Float32Array(D);
    for (let h = 0; h < nHead; h++) c.set(heads[h].out[i], h * headDim);
    concat.push(c);
    const o = linear(c, W.projW, W.projB, D);
    attnOut.push(o);
    const r = new Float32Array(D);
    for (let d = 0; d < D; d++) r[d] = x[i][d] + o[d];
    resid.push(r);
  }

  return { n, tokEmb, posEmb, x, ln, q, k, v, scale, heads, concat, attnOut, resid };
}

// What each head mostly does on this sentence: average weight a token puts on
// itself, on the previous token, on the first token, and on everything else.
// Uses rows i >= 2, where those three positions are all different.
export function headProfile(probs) {
  const n = probs.length;
  const rows = [];
  for (let i = n >= 3 ? 2 : 1; i < n; i++) rows.push(i);
  if (!rows.length) return { self: 1, prev: 0, first: 0, other: 0, label: "self" };
  const acc = { self: 0, prev: 0, first: 0, other: 0 };
  for (const i of rows) {
    const self = probs[i][i];
    const prev = probs[i][i - 1];
    const first = i - 1 > 0 ? probs[i][0] : 0;
    acc.self += self;
    acc.prev += prev;
    acc.first += first;
    acc.other += Math.max(0, 1 - self - prev - first);
  }
  for (const key in acc) acc[key] /= rows.length;
  const label = Object.entries(acc).sort((a, b) => b[1] - a[1])[0][0];
  return { ...acc, label };
}

// ───────────── the rest of the block: LayerNorm 2 + MLP ─────────────
// GPT-2's activation is "gelu_new", the tanh approximation of GELU
// (src/transformers/activations.py, NewGELUActivation).
const GELU_C = Math.sqrt(2 / Math.PI);
export function gelu(x) {
  return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
}

export const D_FF = 4 * D; // 3,072

// resid: the h_i from the attention sub-layer. M: { ln2W, ln2B, fcW, fcB, fc2W, fc2B }.
// Keeps every intermediate for the visualizations.
export function mlpForward(resid, M) {
  const ln2 = [];
  const pre = [];
  const act = [];
  const out = [];
  const block = [];
  for (const r of resid) {
    const L = layerNorm(r, M.ln2W, M.ln2B);
    const a = linear(L.out, M.fcW, M.fcB, D_FF);
    const g = a.map(gelu);
    const o = linear(g, M.fc2W, M.fc2B, D);
    const y = new Float32Array(D);
    for (let d = 0; d < D; d++) y[d] = r[d] + o[d];
    ln2.push(L);
    pre.push(a);
    act.push(g);
    out.push(o);
    block.push(y);
  }
  return { ln2, pre, act, out, block };
}

// ───────────── one whole block, lean version (for the 12-layer stack) ─────────────
// L: { ln1W, ln1B, attnW, attnB, projW, projB, ln2W, ln2B, fcW, fcB, fc2W, fc2B }.
// Returns the attention maps (12 heads × n × n), the two sub-layer updates and the block output.
export function blockForward(x, L) {
  const n = x.length;
  const { nHead, headDim } = CFG;
  const scale = Math.sqrt(headDim);
  const qkv = x.map((xi) => linear(layerNorm(xi, L.ln1W, L.ln1B).out, L.attnW, L.attnB, 3 * D));
  const concat = Array.from({ length: n }, () => new Float32Array(D));
  const probs = [];
  for (let h = 0; h < nHead; h++) {
    const lo = h * headDim;
    const P = [];
    for (let i = 0; i < n; i++) {
      const qi = qkv[i].subarray(lo, lo + headDim);
      const row = new Float64Array(n);
      for (let j = 0; j <= i; j++) row[j] = dot(qi, qkv[j].subarray(D + lo, D + lo + headDim)) / scale;
      const p = softmaxRow(row, i);
      const z = concat[i];
      for (let j = 0; j <= i; j++) {
        const vj = qkv[j].subarray(2 * D + lo, 2 * D + lo + headDim);
        for (let d = 0; d < headDim; d++) z[lo + d] += p[j] * vj[d];
      }
      P.push(Float32Array.from(p));
    }
    probs.push(P);
  }
  const attnOut = [];
  const mid = [];
  const mlpOut = [];
  const out = [];
  for (let i = 0; i < n; i++) {
    const a = linear(concat[i], L.projW, L.projB, D);
    const m = new Float32Array(D);
    for (let d = 0; d < D; d++) m[d] = x[i][d] + a[d];
    const f = linear(linear(layerNorm(m, L.ln2W, L.ln2B).out, L.fcW, L.fcB, D_FF).map(gelu), L.fc2W, L.fc2B, D);
    const y = new Float32Array(D);
    for (let d = 0; d < D; d++) y[d] = m[d] + f[d];
    attnOut.push(a);
    mid.push(m);
    mlpOut.push(f);
    out.push(y);
  }
  return { probs, attnOut, mid, mlpOut, out };
}

// ───────────── output: final LayerNorm + tied unembedding ─────────────
// logits = ln_f(h) · W_Eᵀ. GPT-2 has no separate output matrix: lm_head.weight is wte.weight.
export function finalNorm(hVec, lnfW, lnfB) {
  return layerNorm(hVec, lnfW, lnfB).out;
}

export function logits(hNorm, wte) {
  const V = wte.length / D;
  const out = new Float32Array(V);
  for (let v = 0; v < V; v++) {
    let s = 0;
    const off = v * D;
    for (let d = 0; d < D; d++) s += hNorm[d] * wte[off + d];
    out[v] = s;
  }
  return out;
}

// Softmax over the whole vocabulary at a temperature, as Float64 for small tails.
export function softmaxT(z, temperature = 1) {
  let max = -Infinity;
  for (const v of z) if (v > max) max = v;
  const p = new Float64Array(z.length);
  let sum = 0;
  for (let i = 0; i < z.length; i++) {
    p[i] = Math.exp((z[i] - max) / temperature);
    sum += p[i];
  }
  for (let i = 0; i < z.length; i++) p[i] /= sum;
  return p;
}

// Indices of the k largest values, largest first.
export function topK(arr, k) {
  const idx = [];
  for (let i = 0; i < arr.length; i++) {
    if (idx.length < k) {
      idx.push(i);
      if (idx.length === k) idx.sort((a, b) => arr[b] - arr[a]);
    } else if (arr[i] > arr[idx[k - 1]]) {
      let p = k - 1;
      while (p > 0 && arr[idx[p - 1]] < arr[i]) p--;
      idx.splice(p, 0, i);
      idx.pop();
    }
  }
  if (idx.length < k) idx.sort((a, b) => arr[b] - arr[a]);
  return idx;
}
