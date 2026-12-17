// Raw MCAP clips (foxglove.CompressedVideo, H.264 Annex B) read with range requests and decoded with WebCodecs.
import { McapIndexedReader } from 'https://cdn.jsdelivr.net/npm/@mcap/core@2.4.0/+esm';
import { decompress } from 'https://cdn.jsdelivr.net/npm/fzstd@0.1.1/+esm';

const handlers = { zstd: (buf, size) => decompress(buf, new Uint8Array(Number(size))), '': buf => buf };
const sleep = ms => new Promise(r => setTimeout(r, ms));
const camRank = t => (/label|depth/.test(t) ? 100 : 0) + (+(t.match(/camera(\d+)/)?.[1] ?? 50));

// readable: { size(): Promise<bigint>, read(offset: bigint, length: bigint): Promise<Uint8Array> }
export async function openClip(readable) {
  if (!('VideoDecoder' in window)) throw new Error('this browser has no WebCodecs video decoder');
  const reader = await McapIndexedReader.Initialize({ readable, decompressHandlers: handlers });
  const cams = [], fields = {};
  for (const ch of reader.channelsById.values()) {
    const f = FIELDS[reader.schemasById.get(ch.schemaId)?.name];
    if (f && ch.messageEncoding === 'protobuf') { cams.push(ch.topic); fields[ch.topic] = f; }
  }
  cams.sort((a, b) => camRank(a) - camRank(b) || a.localeCompare(b));
  let t0 = reader.statistics?.messageStartTime, t1 = reader.statistics?.messageEndTime;
  if (t0 == null) for (const c of reader.chunkIndexes) {
    if (t0 == null || c.messageStartTime < t0) t0 = c.messageStartTime;
    if (t1 == null || c.messageEndTime > t1) t1 = c.messageEndTime;
  }
  return { reader, cams, fields, t0, t1, dur: Number(t1 - t0) / 1e9 };
}

// Field numbers of the payload and its format string: foxglove.CompressedVideo (data 3, format 4) and
// foxglove.CompressedImage (data 2, format 3). Either may hold H.264 (Annex B) or still images (JPEG / PNG).
const FIELDS = { 'foxglove.CompressedVideo': [3, 4], 'foxglove.CompressedImage': [2, 3] };
function videoMsg(buf, [DATA, FORMAT] = [3, 4]) {
  let i = 0, data = null, format = '';
  const varint = () => { let x = 0, s = 0, b; do { b = buf[i++]; x += (b & 127) * 2 ** s; s += 7; } while (b & 128 && i < buf.length); return x; };
  while (i < buf.length) {
    const tag = varint(), f = tag >>> 3, w = tag & 7;
    if (w === 2) { const n = varint(); if (f === DATA) data = buf.subarray(i, i + n); else if (f === FORMAT) format = new TextDecoder().decode(buf.subarray(i, i + n)); i += n; }
    else if (w === 0) varint(); else if (w === 1) i += 8; else if (w === 5) i += 4; else break;
  }
  return { data, format };
}
// Walk Annex B NAL units up to the first slice: is it an IDR, and what does the SPS say (for the codec string)?
function scan(d) {
  let sps = null;
  for (let i = 0; i + 4 < d.length; i++) {
    if (d[i] || d[i + 1] || !(d[i + 2] === 1 || (d[i + 2] === 0 && d[i + 3] === 1))) continue;
    const j = d[i + 2] === 1 ? i + 3 : i + 4, type = d[j] & 31;
    if (type === 7) sps = d.subarray(j, j + 4);
    if (type === 5 || type === 1) return { key: type === 5, sps };
    i = j;
  }
  return { key: false, sps };
}
const isH264 = d => d.length > 4 && !d[0] && !d[1] && (d[2] === 1 || (!d[2] && d[3] === 1));
const codecOf = sps => 'avc1.' + [...sps.subarray(1, 4)].map(b => b.toString(16).padStart(2, '0')).join('');

// One decoded frame a second into the clip, as a JPEG blob (for covers).
export async function clipThumb(clip, width = 480) {
  const topic = clip.cams[0];
  if (!topic) throw new Error('no video');
  const start = clip.t0 + BigInt(Math.floor(Math.min(1, clip.dur / 2) * 1e9));
  for await (const m of clip.reader.readMessages({ topics: [topic], startTime: start })) {
    const { data } = videoMsg(m.data, clip.fields[topic]);
    if (!data) continue;
    if (!isH264(data)) return still(data, width);
    const { key, sps } = scan(data);
    if (!key || !sps) continue;
    const frames = [];
    const dec = new VideoDecoder({ output: f => frames.push(f), error: () => {} });
    dec.configure({ codec: codecOf(sps) });
    dec.decode(new EncodedVideoChunk({ type: 'key', timestamp: 0, data }));
    await dec.flush();
    dec.close();
    const f = frames[0];
    if (!f) throw new Error('decode failed');
    const c = document.createElement('canvas');
    c.width = width; c.height = Math.round(f.displayHeight * width / f.displayWidth);
    c.getContext('2d').drawImage(f, 0, 0, c.width, c.height);
    frames.forEach(x => x.close());
    return new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));
  }
  throw new Error('no keyframe');
}

async function still(data, width) {
  const bmp = await createImageBitmap(new Blob([data]));
  const c = document.createElement('canvas');
  c.width = width; c.height = Math.round(bmp.height * width / bmp.width);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  return new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));
}

// Plays every video topic of a clip onto canvases, in step with one clock.
export class ClipPlayer {
  constructor(clip, canvases, onError) {
    this.clip = clip;
    this.onError = onError;
    this.gen = 0;
    this.cams = clip.cams.map((topic, k) => ({ topic, fields: clip.fields[topic], canvas: canvases[k], queue: [], dec: null, cfg: null, needKey: true, fresh: true, images: Promise.resolve() }));
    this.byChannel = new Map();
    for (const ch of clip.reader.channelsById.values()) {
      const c = this.cams.find(x => x.topic === ch.topic);
      if (c) this.byChannel.set(ch.id, c);
    }
  }
  // Drop what is buffered and read again from t seconds.
  seek(t) {
    const gen = ++this.gen;
    this.done = false;
    for (const c of this.cams) {
      c.queue.forEach(f => f.close()); c.queue = [];
      if (c.dec && c.dec.state !== 'closed') { c.dec.reset(); c.dec.configure(c.cfg); }
      c.needKey = true; c.fresh = true;
    }
    this.feed(gen, t);
  }
  async feed(gen, from) {
    const { reader, t0 } = this.clip;
    try {
      // Start 2 s early so the keyframe of the GOP is read too; draw() skips frames before t.
      const startTime = t0 + BigInt(Math.max(0, Math.floor((from - 2) * 1e9)));
      for await (const m of reader.readMessages({ topics: this.cams.map(c => c.topic), startTime })) {
        if (gen !== this.gen) return;
        const c = this.byChannel.get(m.channelId);
        if (c) this.push(c, m.data, Number(m.logTime - t0) / 1e3);
        while (gen === this.gen && this.cams.some(x => x.queue.length + (x.dec?.decodeQueueSize || 0) > 30)) await sleep(15);
      }
      if (gen === this.gen) this.done = true;
    } catch (e) { if (gen === this.gen) this.onError(e); }
  }
  push(c, raw, us) {
    const { data } = videoMsg(raw, c.fields);
    if (!data) return;
    if (!isH264(data)) { // still images: decode in order, off the main thread
      const gen = this.gen, blob = new Blob([data]);
      c.images = c.images.then(() => createImageBitmap(blob)).then(img => {
        if (gen !== this.gen) return img.close();
        c.queue.push({ img, timestamp: us, displayWidth: img.width, displayHeight: img.height, close: () => img.close() });
      }).catch(e => { c.err = e.message; });
      return;
    }
    const { key, sps } = scan(data);
    if (!c.dec) {
      if (!key || !sps) return;
      c.cfg = { codec: codecOf(sps), optimizeForLatency: true };
      c.dec = new VideoDecoder({ output: f => c.queue.push(f), error: e => { c.err = e.message; } });
      c.dec.configure(c.cfg);
    }
    if (c.needKey && !key) return;
    c.needKey = false;
    if (c.dec.state === 'configured') c.dec.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: Math.round(us), data }));
  }
  // Draw the newest frame at or before t; right after a seek, the first one that arrives.
  draw(t) {
    const us = t * 1e6;
    for (const c of this.cams) {
      let f = null;
      while (c.queue.length && c.queue[0].timestamp <= us) { f?.close(); f = c.queue.shift(); }
      if (!f && c.fresh && c.queue.length) f = c.queue.shift();
      if (!f) continue;
      if (c.canvas.width !== f.displayWidth) { c.canvas.width = f.displayWidth; c.canvas.height = f.displayHeight; }
      c.canvas.getContext('2d').drawImage(f.img || f, 0, 0);
      c.drawnAt = f.timestamp / 1e6;
      f.close();
      c.fresh = false;
    }
  }
  // Seconds of decoded video ready ahead of t on the first camera (to hold the clock while buffering).
  ahead(t) {
    const q = this.cams[0]?.queue;
    return q?.length ? q[q.length - 1].timestamp / 1e6 - t : 0;
  }
  close() {
    this.gen++;
    for (const c of this.cams) { c.queue.forEach(f => f.close()); c.queue = []; if (c.dec && c.dec.state !== 'closed') c.dec.close(); }
  }
}
