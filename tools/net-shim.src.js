// Monki web build: gives the game the same "room" API it has inside Claude, backed by
// free public MQTT servers (shiftr.io, EMQX and HiveMQ public brokers). Every message goes through a
// real server over a secure WebSocket, so players connect from any network (no peer-to-peer,
// no NAT problems), with no accounts. We talk to two servers at once: if one is down or slow,
// the other still carries the game. Inside Claude (window.claude exists) this does nothing.
import mqtt from 'mqtt';

// shiftr.io's public broker is on port 443, which every network allows (some block the others' ports)
const BROKERS = [
  'wss://public:public@public.cloud.shiftr.io',
  'wss://broker.emqx.io:8084/mqtt',
  'wss://broker.hivemq.com:8884/mqtt',
];
const PREFIX = 'monkivr/v3/';
const STALE_MS = 8000;     // forget a player we haven't heard from in this long
const BEAT_MS = 1000;      // resend my state at least this often (even if the game tab is idle)
const JOIN_WAIT_MS = 12000;

const rid = () => Array.from(crypto.getRandomValues(new Uint8Array(6)), b => b.toString(36).padStart(2, '0')).join('').slice(0, 10);
const enc = new TextEncoder(), dec = new TextDecoder();

function brokerList() {
  const q = new URLSearchParams(location.search).get('broker');
  return q ? q.split(',') : BROKERS;
}

function makeRoomApi(opts = {}) {
  return {
    async join(name) {
      const room = String(name).toLowerCase().replace(/[^a-z0-9_-]/g, '').slice(0, 40) || 'lobby';
      const base = PREFIX + room;
      const me = rid();
      const others = new Map();       // id -> {peer, sameTab:false, presence, seen, seq}
      let myPresence, seq = 0, left = false, onChange = null, onFail = null;
      const changed = () => { try { onChange && onChange() } catch (e) { console.warn(e) } };

      const clients = (opts.brokers || brokerList()).map(raw => { const u = new URL(raw), user = decodeURIComponent(u.username), pass = decodeURIComponent(u.password); u.username = ''; u.password = ''; return mqtt.connect(u.toString(), {
        ...(user ? {username: user, password: pass} : {}),
        clientId: 'monki_' + me + '_' + Math.random().toString(36).slice(2, 6),
        clean: true, keepalive: 20, reconnectPeriod: 2000, connectTimeout: 10000,
        will: {topic: base + '/bye/' + me, payload: enc.encode('1'), qos: 0, retain: false},
      }) });

      const onMsg = (topic, buf) => {
        if (left) return;
        const parts = topic.slice(base.length + 1).split('/');
        const kind = parts[0], id = parts[1];
        if (!id || id === me) return;
        if (kind === 'bye') { if (others.delete(id)) changed(); return }
        if (kind !== 's') return;
        let msg; try { msg = JSON.parse(dec.decode(buf)) } catch (e) { return }
        if (!msg || typeof msg.q !== 'number') return;
        let p = others.get(id);
        const isNew = !p;
        if (!p) { p = {peer: id, sameTab: false, presence: undefined, seen: 0, seq: -1}; others.set(id, p) }
        if (msg.q <= p.seq && !(msg.q < 5 && p.seq > 50)) { p.seen = performance.now(); return }  // duplicate from the other server
        p.seq = msg.q; p.presence = msg.d; p.seen = performance.now();
        if (isNew) { changed(); send() }   // say hi straight back so they see me at once
      };

      const send = () => {
        if (left || myPresence === undefined) return;
        const payload = enc.encode(JSON.stringify({q: ++seq, d: myPresence}));
        for (const c of clients) if (c.connected) c.publish(base + '/s/' + me, payload, {qos: 0});
      };

      for (const c of clients) {
        c.on('connect', () => { c.subscribe([base + '/s/+', base + '/bye/+'], {qos: 0}); send() });
        c.on('message', onMsg);
        c.on('error', e => console.warn('[monki net]', e && e.message));
      }

      // wait until at least one server is connected
      await new Promise((res, rej) => {
        const t = setTimeout(() => { cleanup(); rej({code: 'no-server'}) }, JOIN_WAIT_MS);
        const ok = () => { cleanup(); res() };
        const cleanup = () => { clearTimeout(t); for (const c of clients) c.off('connect', ok) };
        if (clients.some(c => c.connected)) ok(); else for (const c of clients) c.on('connect', ok);
      }).catch(e => { for (const c of clients) c.end(true); throw e });

      const beat = setInterval(() => {
        send();
        const now = performance.now(); let any = false;
        for (const [id, p] of others) if (now - p.seen > STALE_MS) { others.delete(id); any = true }
        if (any) changed();
      }, BEAT_MS);
      let lastSend = 0;

      return {
        selfId: me,
        servers() { return clients.map(c => c.connected) },
        async presence(obj) {
          if (left) return;
          myPresence = obj;
          const now = performance.now();
          if (now - lastSend < 40) return;   // never more than ~25 a second
          lastSend = now; send();
        },
        peers() { return [{peer: me, sameTab: true, presence: myPresence}, ...others.values()] },
        onPeers(cb, errCb) { onChange = cb; onFail = errCb },
        async leave() {
          if (left) return; left = true; clearInterval(beat); others.clear();
          for (const c of clients) { try { if (c.connected) c.publish(base + '/bye/' + me, enc.encode('1')) } catch (e) {} c.end(false) }
        },
      };
    },
  };
}

window.__monkiRoomApi = makeRoomApi;
window.__monkiBrokers = BROKERS;
if (!window.claude) {
  const api = makeRoomApi();
  window.claude = {use: async cap => (cap === 'room' ? api : null)};
}
