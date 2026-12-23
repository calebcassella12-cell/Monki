// Runs the lip reading model on this phone, away from the page so the camera stays smooth.
// Model: Auto-AVSR (Pingchuan Ma et al.), compressed for browsers by eschmechel. Research and non-commercial use.
import * as ort from './ort/ort.wasm.min.mjs';
import {greedy, beam} from './decode.js';

const MODEL_URL = 'https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/9359b251b8d9b8e2d63bada99013bb92eee3b087/lipread_ctc.int8.onnx';
const MODEL_SHA = 'da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b';
const NAME = 'lipread-da02d72e.onnx';
const SIDE = 96, CUT = 88, EDGE = 4;

let session = null, tokens = null, queue = Promise.resolve();
const tell = (stage, more) => postMessage({type: 'status', stage, ...more});

/* ---------- the model file, kept on the phone ---------- */
async function folder() { try { return await navigator.storage.getDirectory(); } catch { return null; } }
async function saved() {
  const dir = await folder();
  if (!dir) return null;
  try {
    const f = await (await dir.getFileHandle(NAME)).getFile();
    return f.size > 1e6 ? f : null;
  } catch { return null; }
}
async function download() {
  const dir = await folder();
  let part = null, have = 0;
  const chunks = [];
  if (dir) {
    try {
      part = await (await dir.getFileHandle(NAME + '.part', {create: true})).createSyncAccessHandle();
      have = part.getSize();
    } catch { part = null; }              // private browsing: keep it in memory for this visit
  }
  try {
    let r = null;
    if (have) { try { r = await fetch(MODEL_URL, {headers: {Range: 'bytes=' + have + '-'}}); } catch {} }
    if (!r || r.status !== 206) {
      have = 0; if (part) part.truncate(0);
      r = await fetch(MODEL_URL);
      if (!r.ok) throw new Error('The model download was refused (' + r.status + '). Try again later.');
    }
    const total = have + (+r.headers.get('Content-Length') || 203400000);
    const from = r.body.getReader();
    let shown = 0;
    for (;;) {
      const {done, value} = await from.read();
      if (done) break;
      if (part) part.write(value, {at: have}); else chunks.push(value);
      have += value.length;
      if (have - shown > 1e6) { shown = have; tell('downloading', {progress: Math.min(1, have / total), mb: Math.round(total / 1e6)}); }
    }
    tell('checking');
    let bytes;
    if (part) { part.flush(); bytes = new Uint8Array(part.getSize()); part.read(bytes, {at: 0}); }
    else bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
    const sum = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (sum !== MODEL_SHA) { if (part) part.truncate(0); throw new Error('The model download was damaged. Try again.'); }
    if (part) {
      const out = await (await dir.getFileHandle(NAME, {create: true})).createSyncAccessHandle();
      out.truncate(0); out.write(bytes, {at: 0}); out.flush(); out.close();
      part.close(); part = null;
      await dir.removeEntry(NAME + '.part');
    }
    return bytes;
  } catch (e) {
    if (e instanceof TypeError) throw new Error('The download stopped. Check the connection and try again; it picks up where it left off.');
    if (e.name === 'QuotaExceededError') throw new Error('Not enough free space on this phone. The app needs about 450 MB while it installs.');
    throw e;
  } finally { if (part) part.close(); }
}

/* ---------- starting ---------- */
async function start({threads, fetchModel}) {
  try {
    const file = await saved();
    if (!file && !fetchModel) return tell('needed');
    let bytes = file ? new Uint8Array(await file.arrayBuffer()) : await download();
    tell('loading', {fresh: !file});
    tokens = tokens || await (await fetch('tokens.json')).json();
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.wasmPaths = new URL('ort/', import.meta.url).href;
    ort.env.logLevel = 'error';
    // The plain memory settings are a little slower but keep the peak low enough for phones.
    session = await ort.InferenceSession.create(bytes, {executionProviders: ['wasm'], enableCpuMemArena: false, enableMemPattern: false});
    bytes = null;
    await run(new Uint8Array(SIDE * SIDE * 25));
    const t = performance.now();
    await run(new Uint8Array(SIDE * SIDE * 50));
    tell('ready', {pace: (performance.now() - t) / 2000, threads});   // seconds of work per second of talking
  } catch (e) { session = null; tell('error', {error: e && e.message || String(e), threads}); }
}

/* ---------- reading ---------- */
async function run(grey) {
  const T = grey.length / (SIDE * SIDE), x = new Float32Array(T * CUT * CUT);
  for (let t = 0, o = 0; t < T; t++) for (let r = 0; r < CUT; r++) {
    let i = t * SIDE * SIDE + (r + EDGE) * SIDE + EDGE;
    for (let c = 0; c < CUT; c++) x[o++] = (grey[i++] / 255 - 0.421) / 0.165;
  }
  const out = await session.run({video: new ort.Tensor('float32', x, [1, 1, T, CUT, CUT])});
  const y = out.log_probs;
  return {logp: y.data, T: y.dims[0], V: y.dims[1]};
}
onmessage = ({data: m}) => {
  if (m.type === 'start') return void start(m);
  if (m.type !== 'read') return;
  queue = queue.then(async () => {
    try {
      const t = performance.now(), {logp, T, V} = await run(new Uint8Array(m.grey));
      const guesses = m.final ? beam(logp, T, V, tokens) : greedy(logp, T, V, tokens);
      postMessage({type: 'words', id: m.id, guesses, pace: (performance.now() - t) / 1000 / (T / 25)});
    } catch (e) { postMessage({type: 'words', id: m.id, error: e && e.message || String(e)}); }
  });
};
