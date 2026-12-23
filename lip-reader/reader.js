// Runs the lip reading model on this phone, away from the page so the camera stays smooth.
// Model: Auto-AVSR visual speech recognition (Pingchuan Ma et al.), LRS3 checkpoint, compressed to 4 bits.
// Research and non-commercial use.
import * as ort from './ort/ort.wasm.min.mjs';
import {greedy, attentionBeam} from './decode.js';

const PARTS = {"encoder": [["encoder-q4-0.bin", 40000000, "f166b65c3fd5a791d51b18f78644c964bf84cda096e2770ce9efecb9f44858d9"], ["encoder-q4-1.bin", 40000000, "8453d71110d05a125e7155d9e9cde156e1f5487a952a99d526aa3959d94ee474"], ["encoder-q4-2.bin", 40000000, "60e7ae7b34d9b2fc8a775a8a74eb67ad6cd68bfb34d11db0360e95eb9413e9ac"], ["encoder-q4-3.bin", 40000000, "1e6faecaa6b102e46070aefe0a698c7a43bcb929a97c33b8cbbe430d8d6305ed"], ["encoder-q4-4.bin", 10536270, "add496c734f2265a3d9e3e5cbb32b1b108d7091647617bc0500eda1a68181ae9"]], "decoder": [["decoder-q4-0.bin", 40000000, "b4b88ee36a667f6f242d4719d17efceba4f922b7d94d8ab48a81e7e7440e436e"], ["decoder-q4-1.bin", 11733195, "6480011c1a600a9f8c64d87d09d4f713010812e1c3f8482456e5fb5f33995ee3"]]};
const OLD = ['lipread-da02d72e.onnx', 'lipread-da02d72e.onnx.part'];   // the earlier, simpler model
const TOTAL = Object.values(PARTS).flat().reduce((a, p) => a + p[1], 0);
const SIDE = 96, CUT = 88, EDGE = 4;

let enc = null, dec = null, tokens = null, queue = Promise.resolve(), width = 10;
const tell = (stage, more) => postMessage({type: 'status', stage, mb: Math.round(TOTAL / 1e6), ...more});
const hex = async b => [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map(x => x.toString(16).padStart(2, '0')).join('');

/* ---------- the model files, kept on the phone ---------- */
async function folder() { try { return await navigator.storage.getDirectory(); } catch { return null; } }
async function have(dir, name, size) {
  try { const f = await (await dir.getFileHandle(name)).getFile(); return f.size === size ? f : null; } catch { return null; }
}
async function allSaved() {
  const dir = await folder();
  if (!dir) return false;
  for (const [name, size] of Object.values(PARTS).flat()) if (!await have(dir, name, size)) return false;
  return true;
}
async function download() {
  const dir = await folder(), memory = {};
  if (dir) for (const n of OLD) dir.removeEntry(n).catch(() => {});
  let got = 0;
  for (const [name, size, sha] of Object.values(PARTS).flat()) {
    if (dir && await have(dir, name, size)) { got += size; continue; }
    let r;
    try { r = await fetch('model/' + name, {cache: 'no-store'}); }
    catch { throw new Error('The download stopped. Check the connection and try again; it picks up where it left off.'); }
    if (!r.ok) throw new Error('The model download was refused (' + r.status + '). Try again later.');
    const from = r.body.getReader(), buf = new Uint8Array(size);
    let at = 0;
    try {
      for (;;) {
        const {done, value} = await from.read();
        if (done) break;
        if (at + value.length > size) throw new Error('size');
        buf.set(value, at); at += value.length;
        tell('downloading', {progress: (got + at) / TOTAL});
      }
    } catch { throw new Error('The download stopped. Check the connection and try again; it picks up where it left off.'); }
    if (at !== size || await hex(buf) !== sha) throw new Error('Part of the model download was damaged. Try again.');
    if (dir) {
      try {
        const h = await (await dir.getFileHandle(name, {create: true})).createSyncAccessHandle();
        h.truncate(0); h.write(buf, {at: 0}); h.flush(); h.close();
      } catch (e) {
        if (e.name === 'QuotaExceededError') throw new Error('Not enough free space on this phone. The app needs about ' + Math.round(TOTAL / 1e6 * 1.5) + ' MB.');
        memory[name] = buf;                       // private browsing: keep it for this visit only
      }
    } else memory[name] = buf;
    got += size;
  }
  return memory;
}
async function bytesOf(part, memory) {
  const dir = await folder(), size = PARTS[part].reduce((a, p) => a + p[1], 0), out = new Uint8Array(size);
  let at = 0;
  for (const [name] of PARTS[part]) {
    const b = memory[name] || new Uint8Array(await (await (await dir.getFileHandle(name)).getFile()).arrayBuffer());
    out.set(b, at); at += b.length;
  }
  return out;
}

/* ---------- starting ---------- */
async function start({threads, fetchModel}) {
  try {
    const saved = await allSaved();
    if (!saved && !fetchModel) return tell('needed');
    const memory = saved ? {} : await download();
    tell('loading', {fresh: !saved});
    tokens = tokens || await (await fetch('tokens.json')).json();
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmPaths = new URL('ort/', import.meta.url).href;
    ort.env.logLevel = 'error';
    // The plain memory settings are a little slower but keep the peak low enough for phones.
    const opts = {executionProviders: ['wasm'], enableCpuMemArena: false, enableMemPattern: false};
    enc = await ort.InferenceSession.create(await bytesOf('encoder', memory), opts);
    dec = await ort.InferenceSession.create(await bytesOf('decoder', memory), opts);
    await read(new Uint8Array(SIDE * SIDE * 25), true);
    const t = performance.now();
    await read(new Uint8Array(SIDE * SIDE * 50), false);
    const pace = (performance.now() - t) / 2000;          // seconds of quick reading per second of talking
    tell('ready', {pace, threads});
  } catch (e) { enc = dec = null; tell('error', {error: e && e.message || String(e), threads}); }
}

/* ---------- reading ---------- */
async function read(grey, final) {
  const T = grey.length / (SIDE * SIDE), x = new Float32Array(T * CUT * CUT);
  for (let t = 0, o = 0; t < T; t++) for (let r = 0; r < CUT; r++) {
    let i = t * SIDE * SIDE + (r + EDGE) * SIDE + EDGE;
    for (let c = 0; c < CUT; c++) x[o++] = (grey[i++] / 255 - 0.421) / 0.165;
  }
  const out = await enc.run({video: new ort.Tensor('float32', x, [1, 1, T, CUT, CUT])});
  const lp = out.log_probs, V = lp.dims[1];
  if (!final) return greedy(lp.data, lp.dims[0], V, tokens);
  const memory = out.enc;
  const step = async (ys, N, L) => (await dec.run({ys: new ort.Tensor('int64', ys, [N, L]), memory})).logp.data;
  return attentionBeam(lp.data, lp.dims[0], V, tokens, step, {width});
}
onmessage = ({data: m}) => {
  if (m.type === 'start') return void start(m);
  if (m.type !== 'read') return;
  queue = queue.then(async () => {
    try {
      const grey = new Uint8Array(m.grey), t = performance.now(), guesses = await read(grey, m.final);
      const pace = (performance.now() - t) / 1000 / (grey.length / (SIDE * SIDE) / 25);
      // Keep careful reading under about one second per second of talking.
      if (m.final) width = pace > 1.2 ? Math.max(4, width - 2) : pace < 0.5 ? Math.min(10, width + 2) : width;
      postMessage({type: 'words', id: m.id, guesses, pace: m.final ? undefined : pace});
    } catch (e) { postMessage({type: 'words', id: m.id, error: e && e.message || String(e)}); }
  });
};
