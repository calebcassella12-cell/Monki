// Turns the model's per-frame scores into text: a beam search over word pieces (CTC prefix search).
const add = (a, b) => a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));

export function wordsFrom(pieces) {
  const out = [];
  for (const {tok, p} of pieces) {
    if (tok[0] === '<') continue;
    const text = tok.replace('\u2581', '').toLowerCase();
    if (tok[0] === '\u2581' || !out.length) out.push({w: text, p});
    else { const o = out[out.length - 1]; o.w += text; o.p = Math.min(o.p, p); }   // as sure as its least sure piece
  }
  return out.filter(o => o.w).map(o => ({w: o.w, p: Math.round(o.p * 1000) / 1000}));
}

/** Best piece per frame. Quick, used while the person is still talking. */
export function greedy(logp, T, V, tokens) {
  const pieces = [];
  let last = 0;
  for (let t = 0; t < T; t++) {
    let best = 0;
    for (let v = 1, o = t * V; v < V; v++) if (logp[o + v] > logp[o + best]) best = v;
    if (best && best !== last && best !== V - 1) pieces.push({tok: tokens[best], p: Math.exp(logp[t * V + best])});
    last = best;
  }
  return [wordsFrom(pieces)];
}

/** Keeps the most likely whole sentences alive, frame by frame. Returns up to `keep` of them. */
export function beam(logp, T, V, tokens, width = 24, keep = 4) {
  const root = {id: 0, up: null, tok: 0, p: 1, kids: new Map()};
  let ids = 1, live = [{node: root, b: 0, nb: -Infinity}];
  for (let t = 0; t < T; t++) {
    const row = logp.subarray(t * V, t * V + V);
    // Only pieces with a real chance: within e^-9 of the best one, 24 at most.
    let top = -Infinity;
    for (let v = 1; v < V - 1; v++) if (row[v] > top) top = row[v];
    const floor = Math.max(top, row[0]) - 9;
    let cand = [];
    for (let v = 1; v < V - 1; v++) if (row[v] > floor) cand.push(v);
    if (cand.length > 24) cand = cand.sort((a, b) => row[b] - row[a]).slice(0, 24);
    const next = new Map();
    const at = n => { let e = next.get(n.id); if (!e) next.set(n.id, e = {node: n, b: -Infinity, nb: -Infinity}); return e; };
    for (const {node, b, nb} of live) {
      const all = add(b, nb), same = at(node);
      same.b = add(same.b, all + row[0]);
      if (node !== root) {
        same.nb = add(same.nb, nb + row[node.tok]);
        if (t - node.t < 3) node.p = Math.max(node.p, Math.exp(row[node.tok]));
      }
      for (const v of cand) {
        const from = v === node.tok && node !== root ? b : all;
        if (from === -Infinity) continue;
        let kid = node.kids.get(v);
        if (!kid) node.kids.set(v, kid = {id: ids++, up: node, tok: v, p: Math.exp(row[v]), t, kids: new Map()});
        else if (Math.exp(row[v]) > kid.p) { kid.p = Math.exp(row[v]); kid.t = t; }
        const e = at(kid);
        e.nb = add(e.nb, from + row[v]);
      }
    }
    live = [...next.values()].sort((x, y) => add(y.b, y.nb) - add(x.b, x.nb)).slice(0, width);
  }
  const out = [], seen = new Set();
  for (const {node} of live) {
    const pieces = [];
    for (let n = node; n.up; n = n.up) pieces.unshift({tok: tokens[n.tok], p: n.p});
    const words = wordsFrom(pieces), key = words.map(w => w.w).join(' ');
    if (!key || seen.has(key)) continue;
    seen.add(key); out.push(words);
    if (out.length === keep) break;
  }
  return out;
}

/* ---------- joint attention + CTC beam search (as in ESPnet's BatchBeamSearch, ctc weight 0.1) ---------- */
const NEG = -Infinity;
const lse = (a, b) => a === NEG ? b : b === NEG ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));

/** CTC prefix scores for extending one prefix by each token in `cs`. r is [T][2] (ends in token, ends in blank). */
function ctcExtend(x, T, V, r, prevLast, len, cs, eos) {
  const K = cs.length, out = new Float64Array(K), rs = [];
  const sum = new Float64Array(T);
  for (let t = 0; t < T; t++) sum[t] = lse(r[2 * t], r[2 * t + 1]);
  for (let k = 0; k < K; k++) {
    const c = cs[k], nr = new Float64Array(2 * T).fill(NEG);
    if (c === eos) { out[k] = sum[T - 1]; rs.push(null); continue; }
    if (len === 0) nr[0] = x[c];
    const phi = t => (c === prevLast && len > 0) ? r[2 * t + 1] : sum[t];
    const start = Math.max(len, 1);
    let psi = nr[2 * (start - 1)];
    for (let t = start; t < T; t++) {
      const xc = x[t * V + c], p = phi(t - 1);
      nr[2 * t] = lse(nr[2 * (t - 1)], p) + xc;
      nr[2 * t + 1] = lse(nr[2 * (t - 1)], nr[2 * (t - 1) + 1]) + x[t * V];
      psi = lse(psi, p + xc);
    }
    out[k] = psi; rs.push(nr);
  }
  return {psi: out, rs};
}

/**
 * step(ys, N, L) -> Promise<Float32Array [N*V]> runs the attention decoder on N prefixes of length L.
 * Returns up to `keep` sentences, best first, as words with a confidence each.
 */
export async function attentionBeam(logp, T, V, tokens, step, {width = 10, keep = 4, ctcW = 0.1} = {}) {
  const eos = V - 1, attW = 1 - ctcW, pre = Math.floor(width * 1.5);
  const r0 = new Float64Array(2 * T).fill(NEG);
  r0[1] = logp[0];
  for (let t = 1; t < T; t++) r0[2 * t + 1] = r0[2 * (t - 1) + 1] + logp[t * V];
  let live = [{ys: [eos], score: 0, r: r0, psi: 0, probs: []}];
  const done = [];
  for (let i = 0; i < T && live.length; i++) {
    const N = live.length, L = live[0].ys.length, ys = new BigInt64Array(N * L);
    live.forEach((h, n) => h.ys.forEach((y, j) => { ys[n * L + j] = BigInt(y); }));
    const att = await step(ys, N, L);
    const cand = [];
    live.forEach((h, n) => {
      const row = att.subarray(n * V, n * V + V);
      // Only the decoder's favourite few tokens are worth the CTC check.
      const idx = [];
      for (let v = 1; v < V; v++) {
        if (idx.length < pre) { idx.push(v); if (idx.length === pre) idx.sort((a, b) => row[b] - row[a]); continue; }
        if (row[v] > row[idx[pre - 1]]) { let j = pre - 1; while (j > 0 && row[idx[j - 1]] < row[v]) j--; idx.splice(j, 0, v); idx.pop(); }
      }
      if (idx.length < pre) idx.sort((a, b) => row[b] - row[a]);
      const cs = i === T - 1 ? [eos] : idx;
      const {psi, rs} = ctcExtend(logp, T, V, h.r, h.ys[h.ys.length - 1], h.ys.length - 1, cs, eos);
      cs.forEach((c, k) => {
        const s = h.score + attW * row[c] + ctcW * (psi[k] - h.psi);
        cand.push({h, c, s, psi: psi[k], r: rs[k], p: Math.exp(row[c])});
      });
    });
    cand.sort((a, b) => b.s - a.s);
    const next = [];
    for (const k of cand.slice(0, width)) {
      const hyp = {ys: [...k.h.ys, k.c], score: k.s, r: k.r, psi: k.psi, probs: [...k.h.probs, k.p]};
      if (k.c === eos) done.push(hyp); else next.push(hyp);
    }
    live = next;
    // Scores only fall as sentences grow, so stop once nothing running can beat a finished one.
    const best = done.reduce((m, h) => Math.max(m, h.score), NEG);
    if (live.length && live[0].score < best) break;
  }
  done.sort((a, b) => b.score - a.score);
  const out = [], seen = new Set();
  for (const h of done) {
    const words = wordsFrom(h.ys.slice(1, -1).map((y, j) => ({tok: tokens[y], p: h.probs[j]})));
    const key = words.map(w => w.w).join(' ');
    if (!key || seen.has(key)) continue;
    seen.add(key); out.push(words);
    if (out.length === keep) break;
  }
  return out;
}
