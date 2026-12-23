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
