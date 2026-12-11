// Monki web build: gives the game the same "room" API it has inside Claude,
// but backed by Trystero (free peer-to-peer WebRTC, matchmaking over public Nostr relays).
// No accounts or servers of our own. Inside Claude (window.claude exists) this does nothing.
import {joinRoom} from 'trystero';

const APP_ID = 'monki-vr-game/calebcassella12-cell';
const STALE_MS = 12000; // forget a player we haven't heard from in this long

function makeRoomApi() {
  return {
    async join(name) {
      const room = joinRoom({appId: APP_ID, identity: 'none'}, String(name));
      let selfId = 'self';
      try { selfId = (await Promise.race([room.getSelf(), new Promise((_, j) => setTimeout(j, 5000))])).peerId || selfId } catch (e) {}
      const others = new Map(); // peerId -> {peer, sameTab:false, presence, seen}
      let myPresence = undefined;
      let onChange = null, onFail = null, left = false;
      const [sendPres, getPres] = (() => { const a = room.makeAction('pres'); return [a.send, a.onMessage] })();
      const changed = () => { try { onChange && onChange() } catch (e) { console.warn(e) } };

      getPres((data, {peerId}) => {
        if (left) return;
        let p = others.get(peerId);
        const isNew = !p;
        if (!p) { p = {peer: peerId, sameTab: false, presence: undefined, seen: 0}; others.set(peerId, p) }
        p.presence = data; p.seen = performance.now();
        if (isNew) changed();
      });
      room.onPeerJoin(({peerId}) => {
        if (!others.has(peerId)) others.set(peerId, {peer: peerId, sameTab: false, presence: undefined, seen: performance.now()});
        if (myPresence !== undefined) sendPres(myPresence, {target: peerId}).catch(() => {});
        changed();
      }, {replay: true});
      room.onPeerLeave(({peerId}) => { if (others.delete(peerId)) changed() });
      room.onError(e => { console.warn('[monki net]', e?.code, e?.message); if (e?.code === 'room-full' || e?.code === 'banned') { onFail && onFail({code: e.code}) } });
      const sweep = setInterval(() => {
        const now = performance.now(); let any = false;
        for (const [id, p] of others) if (p.presence !== undefined && now - p.seen > STALE_MS) { others.delete(id); any = true }
        if (any) changed();
      }, 2000);

      return {
        async presence(obj) { if (left) return; myPresence = obj; await sendPres(obj).catch(() => {}) },
        peers() { return [{peer: selfId, sameTab: true, presence: myPresence}, ...others.values()] },
        onPeers(cb, errCb) { onChange = cb; onFail = errCb },
        async leave() { if (left) return; left = true; clearInterval(sweep); others.clear(); await room.leave().catch(() => {}) },
      };
    },
  };
}

if (!window.claude) {
  const api = makeRoomApi();
  window.claude = {use: async cap => (cap === 'room' ? api : null)};
}
