// Runs MiniLM (sentence-transformers/all-MiniLM-L6-v2) in a Web Worker, so matching a question stays on this computer.
// Ask with {id, text, tasks: [text]}; the answer is {id, scores: [similarity], seconds}. Ask with {id, all: [text]} to
// compare every sentence with the ones before it; then scores[i][j] is the similarity of i and an earlier j. See make_model.py for the files.
const D = 384, HEADS = 12, MAX = 128;
let model;

async function file(name) {
  const r = await fetch(name);
  if (!r.ok) throw Error(name);
  const j = await r.json(), s = atob(j.data), b = new Uint8Array(s.length);
  for (let i = 0; i < b.length; i++) b[i] = s.charCodeAt(i);
  j.t = {};
  for (const [n, shape, kind, at] of j.tensors) {
    if (kind === "f32") { j.t[n] = new Float32Array(b.buffer, at, shape[0]); continue; }
    const [rows, cols] = shape, scale = new Float32Array(b.buffer, at, rows), from = at + rows * 4;
    if (kind === "i4") { j.t[n] = { cols, row(i, out, o) { for (let c = 0; c < cols; c += 2) { const v = b[from + (i * cols + c) / 2]; out[o + c] = ((v & 15) - 8) * scale[i]; out[o + c + 1] = ((v >> 4) - 8) * scale[i]; } } }; continue; }
    const q = new Int8Array(b.buffer, from, rows * cols), f = new Float32Array(rows * cols);
    for (let r = 0, k = 0; r < rows; r++) for (let c = 0; c < cols; c++, k++) f[k] = q[k] * scale[r];
    j.t[n] = f;
  }
  return j;
}
const load = () => model ||= Promise.all([file("minilm-words.json"), file("minilm-layers.json")]).then(([w, l]) =>
  ({ ids: new Map(w.vocab.map((v, i) => [v, i])), words: w.t.words, t: l.t }));

// BERT's lower-case WordPiece
function tokens(text, ids) {
  const out = [ids.get("[CLS]")], clean = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
  for (const w of clean.match(/[\p{P}$+<=>^`|~]|[\u3400-\u9fff]|[^\s\p{P}$+<=>^`|~\u3400-\u9fff]+/gu) || []) {
    const got = [];
    for (let a = 0; a < w.length;) {
      let b = w.length;
      while (b > a && !ids.has((a ? "##" : "") + w.slice(a, b))) b--;
      if (b === a) { got.length = 0; got.push(ids.get("[UNK]")); break; }
      got.push(ids.get((a ? "##" : "") + w.slice(a, b))); a = b;
    }
    out.push(...got);
  }
  return [...out.slice(0, MAX - 1), ids.get("[SEP]")];
}

function dense(x, n, w, bias, inp, out) {
  const y = new Float32Array(n * out);
  for (let i = 0; i < n; i++) for (let o = 0; o < out; o++) {
    let s = bias[o];
    for (let k = 0, a = i * inp, b = o * inp; k < inp; k++) s += x[a + k] * w[b + k];
    y[i * out + o] = s;
  }
  return y;
}
function norm(x, n, g, b) {
  for (let i = 0; i < n; i++) {
    let m = 0, v = 0;
    for (let k = 0; k < D; k++) m += x[i * D + k];
    m /= D;
    for (let k = 0; k < D; k++) v += (x[i * D + k] - m) ** 2;
    v = Math.sqrt(v / D + 1e-12);
    for (let k = 0; k < D; k++) x[i * D + k] = (x[i * D + k] - m) / v * g[k] + b[k];
  }
  return x;
}
function gelu(x) {                                    // x * the normal distribution, with a close formula for erf
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return x * 0.5 * (1 + (x < 0 ? -erf : erf));
}

function embed(text, { ids, words, t }) {
  const id = tokens(text, ids), n = id.length, hd = D / HEADS, w = k => t[k + ".weight"], b = k => t[k + ".bias"];
  let x = new Float32Array(n * D);
  id.forEach((v, i) => words.row(v, x, i * D));
  const pos = w("embeddings.position_embeddings"), type = w("embeddings.token_type_embeddings");
  for (let i = 0; i < n * D; i++) x[i] += pos[i] + type[i % D];
  norm(x, n, w("embeddings.LayerNorm"), b("embeddings.LayerNorm"));
  for (let l = 0; l < 6; l++) {
    const p = `encoder.layer.${l}.`, a = p + "attention.self.", d = (k, x, i, o) => dense(x, n, w(k), b(k), i, o);
    const q = d(a + "query", x, D, D), k = d(a + "key", x, D, D), v = d(a + "value", x, D, D), mix = new Float32Array(n * D);
    for (let h = 0; h < HEADS; h++) for (let i = 0; i < n; i++) {
      const s = new Float32Array(n);
      let top = -Infinity, sum = 0;
      for (let j = 0; j < n; j++) { let z = 0; for (let c = h * hd; c < (h + 1) * hd; c++) z += q[i * D + c] * k[j * D + c]; s[j] = z / Math.sqrt(hd); top = Math.max(top, s[j]); }
      for (let j = 0; j < n; j++) sum += s[j] = Math.exp(s[j] - top);
      for (let j = 0; j < n; j++) for (let c = h * hd; c < (h + 1) * hd; c++) mix[i * D + c] += s[j] / sum * v[j * D + c];
    }
    const o = d(p + "attention.output.dense", mix, D, D);
    for (let i = 0; i < n * D; i++) o[i] += x[i];
    norm(o, n, w(p + "attention.output.LayerNorm"), b(p + "attention.output.LayerNorm"));
    const f = d(p + "output.dense", d(p + "intermediate.dense", o, D, 4 * D).map(gelu), 4 * D, D);
    for (let i = 0; i < n * D; i++) f[i] += o[i];
    x = norm(f, n, w(p + "output.LayerNorm"), b(p + "output.LayerNorm"));
  }
  const e = new Float32Array(D);
  for (let i = 0; i < n * D; i++) e[i % D] += x[i];
  const len = Math.hypot(...e);
  return e.map(v => v / len);
}

const known = new Map();                              // the listed tasks are read only once
onmessage = async ({ data: { id, text, tasks, all } }) => {
  try {
    const m = await load(), start = performance.now();
    if (all) {
      const v = all.map(s => embed(s, m)), scores = v.map((a, i) => v.slice(0, i).map(b => a.reduce((n, x, k) => n + x * b[k], 0)));
      return postMessage({ id, scores, seconds: (performance.now() - start) / 1000 });
    }
    for (const s of tasks) if (!known.has(s)) known.set(s, embed(s, m));
    const e = embed(text, m);
    postMessage({ id, scores: tasks.map(s => known.get(s).reduce((n, v, i) => n + v * e[i], 0)), seconds: (performance.now() - start) / 1000 });
  } catch (x) { postMessage({ id, error: String(x) }); }
};
