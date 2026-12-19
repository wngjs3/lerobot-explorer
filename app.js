// General LeRobot explorer: any LeRobot v2.x / v3.0 dataset on Hugging Face, read directly in the browser.
// A dataset is one entry in DATASETS. Its "groups" (the cards on the overview) are either
//   merged  — one LeRobot root, grouped by each episode's task string
//   folders — one LeRobot root per task folder inside a repo
//   repos   — one LeRobot root per Hugging Face repo (an org's datasets, or a collection)
//   mcap    — raw MCAP clips (H.264 video topics), one group per skill folder, listed in a prebuilt index
//   shards  — one group per delivery batch, each a few LeRobot roots (shards) picked on the group page; prebuilt index
//   previews — raw (HDF5) task folders that also ship per-camera MP4 previews: the previews are played, no joint data
import { parquetMetadataAsync, parquetSchema, parquetReadObjects } from 'https://cdn.jsdelivr.net/npm/hyparquet@1.33.2/+esm';
import { compressors } from 'https://cdn.jsdelivr.net/npm/hyparquet-compressors@1.1.3/+esm';
import { openClip, clipThumb, ClipPlayer } from './mcap.js?v=2';

const DATASETS = [
  { id: 'droid', title: 'DROID', short: 'DROID', kind: 'merged', repo: 'lerobot/droid_1.0.1',
    note: 'Franka Panda · 3 cameras · a natural-language instruction per episode' },
  { id: 'oxe', title: 'Open X-Embodiment', short: 'OXE', kind: 'repos', collection: 'lerobot/open-x-embodiment-68de658d8b544a43be4c6687',
    note: 'The LeRobot ports of the Open X-Embodiment datasets, one card per source dataset' },
  { id: 'robocoin', title: 'RoboCOIN', short: 'RoboCOIN', kind: 'repos', author: 'RoboCOIN',
    note: 'One dataset per robot × task, many embodiments; some are gated' },
  { id: 'tacverse', title: 'TacVerse', short: 'TacVerse', kind: 'folders', repo: 'TacVerse/TacVerse', roots: ['taccap-g1', 'xtac-umi-g1'], gated: true, hideCams: /tactile/i,
    note: 'Bimanual visuo-tactile (UMI grippers with Xense sensors), one folder per task; gated' },
  { id: 'agibot', title: 'AgiBot World 2026', short: 'AgiBot 2026', kind: 'folders', repo: 'RomanTHT/AgibotWorld2026-Lerobot3.0', taskTitles: true, nested: true,
    roots: ['ImitationLearning/CommercialSpaces', 'ImitationLearning/Home', 'ReinforcementLearning/Home', 'ReinforcementLearning/Industry', 'RichInteraction/CommercialSpaces', 'RichInteraction/Home'],
    source: 'agibot-world/AgiBotWorld2026',
    note: 'AgiBot G2 humanoid, real homes / shops / factories, one folder per task (community LeRobot v3.0 port of the official release); CC BY-NC-SA 4.0' },
  { id: 'agibot-beta', title: 'AgiBot World Beta', short: 'AgiBot Beta', kind: 'repos', collection: 'BAAI-DataCube/agibot-lerobot-v30-217-task-collection-6943bb610ed7622d6682f190',
    only: /AgiBotWorld-Beta_/, strip: /^AgiBotWorld-Beta_G1_task_\d+_/, hideCams: /fisheye/,
    note: 'The ~3,000-hour 2025 release: AgiBot A2D (Genie-1) in homes, supermarkets, offices and factories, one card per task (BAAI LeRobot v3.0 conversion, fisheye cameras hidden); CC BY-NC-SA 4.0' },
  { id: 'bridge', title: 'BridgeData V2', short: 'Bridge', kind: 'merged', repo: 'nvidia/BridgeData2_LeRobot_v3',
    note: 'WidowX 250 arm in 24 toy-kitchen and tabletop scenes · up to 4 cameras · a language instruction per episode (NVIDIA LeRobot v3.0 port); CC BY 4.0' },
  { id: 'bridge-train', title: 'BridgeData V2 · train (256 px)', short: 'Bridge 256', kind: 'merged', repo: 'ZibinDong/bridgedatav2_train',
    note: 'BridgeData V2 train split from the TFDS release, one 256×256 camera per episode (LeRobot v3.0 port by ZibinDong)' },
  { id: 'egodex', title: 'EgoDex', short: 'EgoDex', kind: 'folders', repo: 'griffinlabs/EgoDex-LeRobot-v3.0', roots: ['train', 'test'],
    source: 'apple/ml-egodex',
    note: 'Apple Vision Pro egocentric video of people doing dexterous tabletop tasks, with 3D hand and upper-body pose; one folder per task (LeRobot v3.0 port by griffinlabs); CC BY-NC-ND 4.0' },
  { id: 'egoverse', title: 'EgoVerse', short: 'EgoVerse', kind: 'repos', gated: true, link: 'https://huggingface.co/collections/Jay-Ye/unidata',
    ids: ['Jay-Ye/EgoVerse-Mecka-LeRobot-V3.0', 'Jay-Ye/EgoVerse-Scale-LeRobot-V3.0', 'Jay-Ye/EgoVerse-Aria-LeRobot-V3.0'],
    note: 'Egocentric video of people doing everyday manipulation, with head pose, gaze and 3D hand keypoints; one card per capture source (LeRobot v3.0 ports by Jay-Ye); gated; CC BY-SA 4.0' },
  { id: 'realomni', title: 'RealOmni (GenDAS gripper)', short: 'RealOmni', kind: 'mcap', repo: 'genrobot2025/10Kh-RealOmin-OpenData', index: 'realomni.json', gated: true,
    note: 'Bimanual handheld-gripper demonstrations in thousands of real homes, fisheye + wrist cameras; raw MCAP clips played in the browser, one card per skill; gated; CC BY-SA 4.0' },
  { id: 'human1m', title: 'PhysicalAI Human-1M · 100K h', short: 'Human-1M', kind: 'shards', repo: 'buckets/nvidia/human-1m-100k-oss', index: 'human1m.json',
    link: 'https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K',
    note: 'NVIDIA egocentric human demonstrations of real work: stereo head camera + wrist cameras, hand and head tracking, a task per episode; one card per delivery batch (LeRobot v3.0 shards in a Hugging Face bucket); CC BY 4.0' },
  { id: 'robodojo', title: 'RoboDojo · sim training data', short: 'RoboDojo', kind: 'merged', repo: 'RoboDojo-Benchmark/RoboDojo', prefix: 'data/RoboDojo_lerobot_v30_video/',
    note: 'Training demonstrations for the RoboDojo benchmark: 35 Isaac Sim bimanual tasks × 100 episodes, head + 2 wrist cameras (official LeRobot v3.0 copy); non-commercial research use' },
  { id: 'robodojo-real', title: 'RoboDojo · real training data', short: 'RoboDojo Real', kind: 'previews', repo: 'RoboDojo-Benchmark/RoboDojo', base: 'data/RoboDojo_real',
    episodes: 100, fps: 25, cams: ['cam_head', 'cam_left_wrist', 'cam_right_wrist'],
    tasks: [['cap_pen', 'piper_x'], ['classify_objects', 'piper_x'], ['cover_blocks', 'arx_x5'], ['disassemble_LEGO', 'piper_x'], ['fill_pen_holder', 'piper'], ['hang_mugs', 'piper_x'],
      ['insert_charger', 'piper'], ['insert_tubes', 'arx_x5'], ['make_bread', 'arx_x5'], ['make_food', 'arx_x5'], ['pack_and_pour_fruit', 'arx_x5'], ['pack_objects_into_backpack', 'piper_x'],
      ['put_objects_into_basket', 'piper'], ['stack_and_cover_blocks', 'piper'], ['stack_bowls', 'piper'], ['stand_up_bottles', 'piper'], ['store_in_safe', 'arx_x5'], ['sweep_blocks', 'piper_x']],
    note: 'Real-robot demonstrations for the RoboDojo benchmark: 18 tasks × 100 episodes on Piper, Piper X and ARX X5 arms. The raw data is HDF5, so the per-camera preview videos are played (no joint charts); non-commercial research use' },
];
const DS = Object.fromEntries(DATASETS.map(d => [d.id, d]));

const HFD = 'https://huggingface.co/datasets';
const HAPI = 'https://huggingface.co/api';
const WEEK = 7 * 864e5;
const CAMERA_HINTS = ['top', 'high', 'head', 'exterior', 'front', 'static', 'image', 'left', 'right', 'wrist', 'hand', 'gripper', 'tactile'];

const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const enc = p => p.split('/').map(encodeURIComponent).join('/');
const label = s => s.replace(/[-_]+/g, ' ');
const fmt = n => n == null ? '–' : Math.round(n).toLocaleString('en-US');
const fmtTime = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const num = v => typeof v === 'bigint' ? Number(v) : v;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const ls = {
  get: k => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
  del: k => { try { localStorage.removeItem(k); } catch { /* private mode */ } },
};

// Shared with the other explorers on this origin. Optional: only gated datasets need it.
let token = ls.get('hf_token');
const auth = () => token ? { Authorization: 'Bearer ' + token } : {};

// ---------- HTTP: rate limit pause, errors, cache ----------
class AuthError extends Error { name = 'AuthError'; }
class GatedError extends Error { name = 'GatedError'; }
let pauseUntil = 0, bannerTimer = null;
function rateLimited(r) {
  const t = +(/;t=(\d+)/.exec(r.headers.get('ratelimit') || '')?.[1] ?? 60);
  pauseUntil = Math.max(pauseUntil, Date.now() + (t + 1) * 1000);
  if (bannerTimer) return;
  const tick = () => {
    const left = Math.ceil((pauseUntil - Date.now()) / 1000);
    if (left <= 0) { $('ratelimit').classList.add('hidden'); clearInterval(bannerTimer); bannerTimer = null; return; }
    $('ratelimit').textContent = `Hugging Face rate limit reached — loading resumes in ${left}s`;
    $('ratelimit').classList.remove('hidden');
  };
  tick();
  bannerTimer = setInterval(tick, 1000);
}
// Collections are public, and fine-grained tokens without the collections scope get a 403 for them: ask without the token first.
async function collection(id) {
  const url = `${HAPI}/collections/${id}`;
  const r = await fetch(url).catch(() => null);
  return (r?.ok ? r : await hf(url)).json();
}
async function hf(url, opts = {}) {
  let r;
  for (let attempt = 0; ; attempt++) {
    const wait = pauseUntil - Date.now();
    if (wait > 0) await sleep(wait);
    r = await fetch(url, { ...opts, headers: { ...auth(), ...(opts.headers || {}) } });
    if (r.status !== 429 || attempt === 6) break;
    rateLimited(r);
  }
  if (r.status === 401 || r.status === 403) {
    const gated = /gated/i.test(r.headers.get('x-error-code') || '') || /restricted|gated/i.test(r.headers.get('x-error-message') || '');
    throw gated ? new GatedError(token ? 'no access' : 'gated') : new AuthError(String(r.status));
  }
  if (!r.ok) throw new Error(`${r.status} ${url.replace(HFD, '').replace(HAPI, '')}`);
  return r;
}

const CACHE = 'lerobot-explorer-v1';
const ckey = k => new URL('__cache/' + encodeURIComponent(k), location.href).href;
async function cacheGet(key, maxAge) {
  try {
    const r = await (await caches.open(CACHE)).match(ckey(key));
    if (!r || (maxAge && Date.now() - +r.headers.get('x-time') > maxAge)) return null;
    return r;
  } catch { return null; }
}
async function cachePut(key, body, type) {
  try {
    await (await caches.open(CACHE)).put(ckey(key), new Response(body, { headers: { 'content-type': type, 'x-time': String(Date.now()) } }));
  } catch { /* cache unavailable */ }
}
// Precomputed answers for the same keys, built by tools/build_cache.py into cache/<dataset>.json.
// Episode lists there are columns ({ cols, tasks, rows }); expanded here into the row objects loadEpisodes returns.
const pre = new Map();
const preLoaded = new Map();
function loadPre(ds) {
  if (!preLoaded.has(ds.id)) preLoaded.set(ds.id, fetch(`cache/${ds.id}.json`)
    .then(r => r.ok ? r.json() : {})
    .then(o => { for (const [k, v] of Object.entries(o)) if (k !== '_built') pre.set(k, v); return o._built; })
    .catch(() => null));
  return preLoaded.get(ds.id);
}
function preGet(key) {
  const v = pre.get(key);
  if (!v?.cols || !v.rows) return v;
  return v.rows.map(r => Object.fromEntries(v.cols.map((c, i) => [c, c === 'task' ? v.tasks[r[i]] : r[i]])));
}
async function cachedJSON(key, maxAge, load) {
  const p = preGet(key);
  if (p !== undefined) return p;
  const hit = await cacheGet(key, maxAge);
  if (hit) return hit.json();
  const v = await load();
  await cachePut(key, JSON.stringify(v), 'application/json');
  return v;
}
async function pages(url) {
  const out = [];
  while (url) {
    const r = await hf(url);
    out.push(...await r.json());
    url = /<([^>]+)>;\s*rel="next"/.exec(r.headers.get('link') || '')?.[1];
  }
  return out;
}
// A repo is a dataset id, or 'buckets/<owner>/<name>' for a Hugging Face storage bucket (no revisions, recursive listing by default).
const isBucket = repo => repo.startsWith('buckets/');
const resolveUrl = (repo, path) => isBucket(repo) ? `https://huggingface.co/${repo}/resolve/${enc(path)}` : `${HFD}/${repo}/resolve/main/${enc(path)}`;
const tree = (repo, path, recursive = true) => cachedJSON(`tree:${repo}:${path}:${recursive}`, WEEK, async () =>
  (await pages(isBucket(repo) ? `${HAPI}/${repo}/tree/${enc(path)}?limit=1000&recursive=${recursive}` : `${HAPI}/datasets/${repo}/tree/main/${enc(path)}?limit=1000${recursive ? '&recursive=true' : ''}`))
    .map(it => ({ path: it.path, dir: it.type === 'directory' })));

const signed = new Map();
async function sign(url, force = false) {
  const c = signed.get(url);
  if (c && !force && Date.now() - c.t < 40 * 60e3) return c;
  const r = await hf(url, { headers: { Range: 'bytes=0-0' } });
  const size = +(r.headers.get('content-range') || '').split('/')[1];
  await r.arrayBuffer();
  const v = { url: r.url, size, t: Date.now(), direct: r.url.startsWith('https://huggingface.co/') };
  signed.set(url, v);
  return v;
}
async function range(s, a, b) {
  const r = await fetch(s.url, { headers: { ...(s.direct ? auth() : {}), Range: `bytes=${a}-${b}` } });
  if (r.status !== 206 && r.status !== 200) throw new Error('range ' + r.status);
  const buf = await r.arrayBuffer();
  return r.status === 200 ? buf.slice(a, b + 1) : buf;
}
async function readParquet(url, pick, rows = {}) {
  const s = await sign(url);
  const file = { byteLength: s.size, slice: (a, b) => range(s, a, (b ?? s.size) - 1) };
  const metadata = await parquetMetadataAsync(file);
  const names = parquetSchema(metadata).children.map(c => c.element.name);
  return parquetReadObjects({ file, metadata, columns: names.filter(pick), compressors, ...rows });
}
// "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
const fill = (tpl, vars) => tpl.replace(/\{(\w+)(?::0?(\d+)d)?\}/g, (_, k, w) => w ? String(vars[k]).padStart(+w, '0') : vars[k]);

// ---------- a LeRobot root: info, episodes, file locations ----------
const roots = new Map();
function root(repo, prefix = '') {
  const key = repo + ':' + prefix;
  if (!roots.has(key)) roots.set(key, { repo, prefix, key });
  return roots.get(key);
}
const fileUrl = (r, path) => resolveUrl(r.repo, r.prefix + path);
const treeUrl = r => isBucket(r.repo) ? `https://huggingface.co/${r.repo}/tree/${enc(r.prefix.replace(/\/$/, ''))}` : `${HFD}/${r.repo}/tree/main/${enc(r.prefix.replace(/\/$/, ''))}`;
const isV3 = info => /^v3/.test(info.codebase_version || '');

function loadInfo(r) {
  return r.infoP ??= cachedJSON(`info:${r.key}`, WEEK, async () => (await hf(fileUrl(r, 'meta/info.json'))).json())
    .catch(e => { r.infoP = null; throw e; });
}
const cameras = info => Object.entries(info.features || {}).filter(([, f]) => f.dtype === 'video').map(([k]) => k)
  .sort((a, b) => {
    const rank = k => { k = k.toLowerCase(); if (/tactile|marker|depth/.test(k)) return 100; const i = CAMERA_HINTS.findIndex(h => k.includes(h)); return i < 0 ? 99 : i; };
    return rank(a) - rank(b) || a.localeCompare(b);
  });

// Episode index rows: { episode_index, length, task, ...file locations }. v3 reads only the needed parquet columns.
function loadEpisodes(r) {
  return r.epsP ??= cachedJSON(`eps:${r.key}`, WEEK, async () => {
    const info = await loadInfo(r);
    const rows = [];
    if (isV3(info)) {
      const files = (await tree(r.repo, r.prefix + 'meta/episodes')).filter(f => !f.dir && f.path.endsWith('.parquet')).map(f => f.path).sort();
      for (const path of files) {
        const url = resolveUrl(r.repo, path);
        for (const x of await readParquet(url, n => ['episode_index', 'length', 'tasks', 'dataset_from_index', 'dataset_to_index'].includes(n) || /^(data|videos)\//.test(n))) {
          const o = { task: String((Array.isArray(x.tasks) ? x.tasks[0] : x.tasks) ?? '') };
          for (const [k, v] of Object.entries(x)) if (k !== 'tasks') o[k] = num(v);
          rows.push(o);
        }
      }
    } else {
      const text = await (await hf(fileUrl(r, 'meta/episodes.jsonl'))).text();
      for (const line of text.split('\n')) {
        if (!line.trim()) continue;
        const x = JSON.parse(line);
        rows.push({ episode_index: x.episode_index, length: x.length, task: String((x.tasks || [])[0] ?? '') });
      }
    }
    return rows.sort((a, b) => a.episode_index - b.episode_index);
  }).catch(e => { r.epsP = null; throw e; });
}

function videoRef(r, info, ep, cam) {
  if (isV3(info)) {
    return {
      url: fileUrl(r, fill(info.video_path, { video_key: cam, chunk_index: ep[`videos/${cam}/chunk_index`] ?? 0, file_index: ep[`videos/${cam}/file_index`] ?? 0 })),
      from: ep[`videos/${cam}/from_timestamp`] ?? 0,
      to: ep[`videos/${cam}/to_timestamp`] ?? ep.length / info.fps,
    };
  }
  const episode_chunk = Math.floor(ep.episode_index / (info.chunks_size || 1000));
  return { url: fileUrl(r, fill(info.video_path, { episode_chunk, video_key: cam, episode_index: ep.episode_index })), from: 0, to: ep.length / info.fps };
}
function dataUrl(r, info, ep) {
  if (isV3(info)) return fileUrl(r, fill(info.data_path, { chunk_index: ep['data/chunk_index'] ?? 0, file_index: ep['data/file_index'] ?? 0 }));
  const episode_chunk = Math.floor(ep.episode_index / (info.chunks_size || 1000));
  return fileUrl(r, fill(info.data_path, { episode_chunk, episode_index: ep.episode_index }));
}
// First frame of the first episode, without reading the episode index (works for v2 and v3 layouts).
function coverRef(r, info) {
  const cam = cameras(info)[0];
  if (!cam) return null;
  return isV3(info)
    ? { url: fileUrl(r, fill(info.video_path, { video_key: cam, chunk_index: 0, file_index: 0 })), t: 1 }
    : { url: fileUrl(r, fill(info.video_path, { episode_chunk: 0, video_key: cam, episode_index: 0 })), t: 0.5 };
}

// ---------- facets from instruction text (as in the DROID visualizer: task verb + object) ----------
const normTask = t => String(t || '').trim().replace(/\s+/g, ' ').replace(/[.!]+$/, '').toLowerCase();
const verbOf = t => (/^[a-z]+/i.exec(String(t).trim())?.[0] || '').toLowerCase() || 'other';
const OBJECTS = Object.entries({
  marker: 'marker|pen|sharpie|pencil|highlighter', cloth: 'cloth|towel|rag|napkin|tissue|shirt|sock|clothes', cup: 'cup|glass',
  mug: 'mug', bottle: 'bottle|can', bowl: 'bowl|pot|pan', block: 'block|lego|cube|brick', drawer: 'drawer', lid: 'lid|cap|cover',
  door: 'door|cabinet|cupboard|fridge|microwave|oven|shelf', utensil: 'spoon|fork|knife|spatula|ladle|chopstick', toy: 'toy|plush|doll|stuffed',
  food: 'apple|banana|orange|lemon|tomato|pepper|carrot|fruit|vegetable|corn|potato|bread|egg', box: 'box|bin|basket|container|bag',
  plate: 'plate|dish|tray', tap: 'tap|faucet|sink', switch: 'switch|button|knob|lamp|light',
}).map(([k, w]) => [k, new RegExp(`\\b(${w})(e?s)?\\b`, 'i')]);
const objectOf = t => OBJECTS.find(([, re]) => re.test(t))?.[0] || 'other';
const FACETS = [['task type', verbOf], ['object', objectOf]];

// Chip rows: facet → value (count). sel is { [facet]: value }; extra rows (e.g. exact task) are passed in.
function drawFacets(box, items, text, weight, sel, onPick, extra = []) {
  const rows = [...FACETS, ...extra].map(([name, fn]) => {
    const counts = new Map();
    for (const it of items) {
      if (!FACETS.concat(extra).every(([n, f]) => n === name || !sel[n] || f(text(it)) === sel[n])) continue;
      const v = fn(text(it));
      counts.set(v, (counts.get(v) || 0) + weight(it));
    }
    const top = [...counts].filter(([v]) => v !== 'other').sort((a, b) => b[1] - a[1]).slice(0, name === 'task' ? 30 : 14);
    if (counts.has('other')) top.push(['other', counts.get('other')]);
    if (sel[name] && !top.some(([v]) => v === sel[name])) top.unshift([sel[name], counts.get(sel[name]) || 0]);
    return `<div class="facet"><b>${name}</b><button data-f="${esc(name)}" data-v="" class="${sel[name] ? '' : 'on'}">all</button>${top.map(([v, n]) =>
      `<button data-f="${esc(name)}" data-v="${esc(v)}" class="${sel[name] === v ? 'on' : ''}">${esc(v)} <small>${fmt(n)}</small></button>`).join('')}</div>`;
  });
  box.innerHTML = rows.join('');
  box.classList.toggle('hidden', !items.length);
  box.querySelectorAll('button').forEach(b => b.onclick = () => {
    sel[b.dataset.f] = b.dataset.v || null;
    onPick();
  });
}
const facetMatch = (t, sel, extra = []) => FACETS.concat(extra).every(([n, f]) => !sel[n] || f(t) === sel[n]);

// ---------- groups of a dataset ----------
// Each group: { key, label, root, episodes?, frames?, eps? (merged only), info? }
async function loadGroups(ds) {
  if (ds.groups) return ds.groups;
  if (ds.kind === 'merged') {
    const r = root(ds.repo, ds.prefix || '');
    const [info, eps] = await Promise.all([loadInfo(r), loadEpisodes(r)]);
    const by = new Map();
    for (const e of eps) {
      const k = normTask(e.task);
      let g = by.get(k);
      if (!g) by.set(k, g = { key: k, label: e.task.trim() || '(no task)', root: r, eps: [], frames: 0 });
      g.eps.push(e);
      g.frames += e.length;
    }
    ds.fps = info.fps;
    ds.groups = [...by.values()].map(g => ({ ...g, episodes: g.eps.length, hours: g.frames / info.fps / 3600, info }));
    ds.all = { key: '*', label: 'All episodes', root: r, eps, episodes: eps.length, frames: eps.reduce((a, e) => a + e.length, 0), info };
    ds.all.hours = ds.all.frames / info.fps / 3600;
  } else if (ds.kind === 'previews') {
    // A fake v2 info whose video_path points at the preview MP4s; episodes have no known length until a video loads.
    const info = { codebase_version: 'raw HDF5 · MP4 previews', fps: ds.fps, chunks_size: 1e9, video_path: 'preview_video/episode_{episode_index:07d}_{video_key}.mp4',
      features: Object.fromEntries(ds.cams.map(c => [c, { dtype: 'video' }])) };
    ds.fps = info.fps;
    ds.groups = ds.tasks.map(([name, robot]) => {
      const r = root(ds.repo, `${ds.base}/${name}/${robot}/`);
      r.infoP = Promise.resolve(info);
      r.epsP = Promise.resolve(Array.from({ length: ds.episodes }, (_, k) => ({ episode_index: k, length: 0, task: label(name) })));
      return { key: name, label: name, robot, episodes: ds.episodes, root: r, info };
    });
  } else if (ds.kind === 'mcap') {
    // [skill path, first clip of the first batch, [[batch folder, clips, bytes], ...]]
    const idx = await (await fetch(ds.index)).json();
    ds.groups = idx.skills.map(([key, first, batches]) => {
      const parts = key.split('/');
      const clips = batches.reduce((a, b) => a + b[1], 0), gb = batches.reduce((a, b) => a + b[2], 0) / 1e9;
      return { key, label: parts.pop(), sub: parts.filter(x => x !== 'domestic_services').map(x => label(x.replace(/[[\]]/g, ''))).join(' · '),
        gated: ds.gated, batches, first: `${key}/${batches[0][0]}/${first}`, episodes: clips, gb, hours: gb, root: root(ds.repo, key + '/') };
    });
  } else if (ds.kind === 'shards') {
    // [vendor, batch, date yyyymmdd, hours, shard count (shard_00…) or shard names]
    const idx = await (await fetch(ds.index)).json();
    const vendors = [...new Set(idx.batches.map(b => b[0]))].sort();
    ds.groups = idx.batches.map(([vendor, batch, date, hours, sh]) => {
      const shards = Array.isArray(sh) ? sh : Array.from({ length: sh }, (_, i) => `shard_${String(i).padStart(2, '0')}`);
      const key = `${vendor}/${batch}`;
      return { key, label: `${String(date || '').replace(/(\d{4})(\d\d)(\d\d)/, '$1-$2-$3')} · ${batch.slice(6, 14)}`, hours, shards,
        sub: `vendor ${vendors.indexOf(vendor) + 1} · ${shards.length} shard${shards.length > 1 ? 's' : ''}`, root: root(ds.repo, `${idx.prefix}${key}/v0/${shards[0]}/`) };
    });
  } else if (ds.kind === 'folders') {
    // nested: a task folder without meta/ holds several LeRobot roots one level down (cached, it costs a listing per folder)
    const list = async () => {
      const tops = await Promise.all(ds.roots.map(top => tree(ds.repo, top, false)));
      const dirs = tops.flat().filter(d => d.dir).map(d => d.path);
      if (!ds.nested) return dirs.map(p => [p, p.split('/').pop()]);
      const kids = await Promise.all(dirs.map(p => tree(ds.repo, p, false)));
      return dirs.flatMap((p, i) => kids[i].some(k => k.dir && k.path.endsWith('/meta'))
        ? [[p, p.split('/').pop()]]
        : kids[i].filter(k => k.dir).map(k => [k.path, k.path.split('/').slice(-2).join(' ')]));
    };
    const dirs = ds.nested ? await cachedJSON(`dirs:${ds.id}`, WEEK, list) : await list();
    ds.groups = dirs.map(([p, name]) => ({ key: p, label: name, sub: p.split('/').slice(0, ds.roots[0].split('/').length).join(' · '), root: root(ds.repo, p + '/') }));
  } else {
    const ids = ds.ids ? ds.ids.map(id => [id, !!ds.gated]) : await cachedJSON(`repos:${ds.id}`, WEEK, async () => ds.collection
      ? (await collection(ds.collection)).items.filter(i => i.type === 'dataset').map(i => [i.id, !!i.gated])
      : (await pages(`${HAPI}/datasets?author=${encodeURIComponent(ds.author)}&limit=1000`)).map(d => [d.id, !!d.gated]));
    ds.groups = ids.filter(([id]) => !ds.only || ds.only.test(id))
      .map(([id, gated]) => ({ key: id, label: ds.strip ? id.split('/').pop().replace(ds.strip, '') : id.split('/').pop(), gated, root: root(id) }));
  }
  // Stats, robot types and task titles from the precomputed cache, so cards don't wait for one request each.
  for (const g of ds.groups) {
    const info = pre.get(`info:${g.root.key}`);
    if (info) applyInfo(g, info);
    const task = pre.get(`task:${g.root.key}`);
    if (ds.taskTitles && typeof task === 'string') g.task = task.trim().replace(/\.$/, '');
  }
  return ds.groups;
}
// Folders named by number (task_3400): show the first task string instead. v3 keeps them in meta/tasks.parquet.
function loadTaskTitle(ds, g) {
  if (!ds.taskTitles || g.task != null || !g.info) return;
  g.task = '';
  const r = g.root;
  cachedJSON(`task:${r.key}`, WEEK, async () => isV3(g.info)
    ? String((await readParquet(fileUrl(r, 'meta/tasks.parquet'), n => n === 'task'))[0]?.task ?? '')
    : String(JSON.parse((await (await hf(fileUrl(r, 'meta/tasks.jsonl'))).text()).split('\n')[0] || '{}').task ?? ''))
    .then(t => { g.task = t.trim().replace(/\.$/, ''); g.repaint?.(); }).catch(() => {});
}
function applyInfo(g, info) {
  g.info = info;
  g.episodes = info.total_episodes;
  g.frames = info.total_frames;
  g.hours = info.total_frames / info.fps / 3600;
  g.robot = info.robot_type && info.robot_type !== 'unknown' ? info.robot_type : '';
}

// ---------- thumbnails (one decoded frame, cached as JPEG) and lazy card stats ----------
const thumbs = new Map();
async function grabFrame(url, t) {
  const key = `thumb:${url}@${t.toFixed(2)}`;
  if (thumbs.has(key)) return thumbs.get(key);
  const hit = await cacheGet(key);
  if (hit) { const u = URL.createObjectURL(await hit.blob()); thumbs.set(key, u); return u; }
  const s = await sign(url);
  const v = document.createElement('video');
  v.crossOrigin = 'anonymous'; v.muted = true; v.preload = 'auto'; v.playsInline = true;
  v.src = s.url;
  try {
    await new Promise((res, rej) => {
      const timer = setTimeout(() => rej(new Error('timeout')), 30e3);
      v.onerror = () => { clearTimeout(timer); rej(new Error(v.error?.code === 4 ? 'codec unsupported' : 'video error')); };
      v.onloadedmetadata = () => { v.currentTime = Math.min(t, Math.max(0, v.duration - 0.1)); };
      v.onseeked = () => { clearTimeout(timer); res(); };
    });
    const w = 480, h = Math.round(v.videoHeight * w / v.videoWidth) || 300;
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    c.getContext('2d').drawImage(v, 0, 0, w, h);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));
    await cachePut(key, blob, 'image/jpeg');
    const u = URL.createObjectURL(blob);
    thumbs.set(key, u);
    return u;
  } finally { v.removeAttribute('src'); v.load(); }
}

// MCAP clips: byte ranges of the signed file, and a cover frame decoded with WebCodecs (cached as JPEG).
// For playback, reads go through 4 MB blocks fetched two ahead, so chunk-by-chunk reading doesn't wait on each request.
const BLOCK = 4 << 20;
async function mcapReadable(url, ahead = false) {
  const s = await sign(url);
  const blocks = new Map();
  const block = i => {
    if (!blocks.has(i)) {
      const a = i * BLOCK, b = Math.min(s.size, a + BLOCK) - 1;
      const p = range(s, a, b).then(x => new Uint8Array(x));
      p.catch(() => blocks.delete(i));
      blocks.set(i, p);
    }
    return blocks.get(i);
  };
  const read = async (off, len) => {
    off = Number(off); len = Number(len);
    if (!len) return new Uint8Array(0);
    if (!ahead || off > s.size - (1 << 20)) return new Uint8Array(await range(s, off, off + len - 1)); // index at the end: read as is
    const first = Math.floor(off / BLOCK), last = Math.floor((off + len - 1) / BLOCK);
    for (let i = last + 1; i <= last + 2 && i * BLOCK < s.size; i++) block(i);
    for (const k of blocks.keys()) if (k < first - 1) blocks.delete(k);
    if (first === last) { const b = await block(first); return b.subarray(off - first * BLOCK, off - first * BLOCK + len); }
    const out = new Uint8Array(len);
    for (let i = first; i <= last; i++) {
      const b = await block(i), a = Math.max(off, i * BLOCK), z = Math.min(off + len, i * BLOCK + b.length);
      out.set(b.subarray(a - i * BLOCK, z - i * BLOCK), a - off);
    }
    return out;
  };
  return { size: async () => BigInt(s.size), read };
}
async function mcapThumb(url) {
  const key = `thumb:${url}`;
  if (thumbs.has(key)) return thumbs.get(key);
  const hit = await cacheGet(key);
  const blob = hit ? await hit.blob() : await clipThumb(await openClip(await mcapReadable(url)));
  if (!hit) await cachePut(key, blob, 'image/jpeg');
  const u = URL.createObjectURL(blob);
  thumbs.set(key, u);
  return u;
}

// One queue for everything a card needs from the network (stats, then the cover), visible cards first.
const PARALLEL = 4;
const pending = new Set();
let active = 0;
const observer = new IntersectionObserver(entries => {
  for (const e of entries) e.isIntersecting ? pending.add(e.target) : pending.delete(e.target);
  pump();
}, { rootMargin: '300px' });
function pump() {
  while (active < PARALLEL && pending.size) {
    const el = pending.values().next().value;
    pending.delete(el);
    observer.unobserve(el);
    if (!el.isConnected) continue;
    active++;
    (async () => {
      try {
        let ref = await el._load();
        if (!ref) return;
        let url;
        try { url = ref.grab ? await ref.grab() : await grabFrame(ref.url, ref.t); }
        catch (e) { if (!ref.fallback || !(ref = await ref.fallback())) throw e; url = await grabFrame(ref.url, ref.t); }
        if (!el.isConnected) return;
        el.querySelector('img').src = url;
        el.classList.add('loaded');
      } catch (e) {
        el.classList.add('failed');
        el.dataset.err = e instanceof GatedError ? (token ? '🔒 no access' : '🔒 gated') : e.message.slice(0, 24);
      } finally { active--; pump(); }
    })();
  }
}
const lazy = (el, fn) => { el._load = fn; observer.observe(el); };

// ---------- overview ----------
const msg = (t, html = false) => { html ? $('message').innerHTML = t || '' : $('message').textContent = t || ''; };
const state = { sort: ls.get('lr-sort') || 'episodes', epSort: ls.get('lr-ep-sort') || 'index', view: ls.get('lr-view') || 'table', mode: 'dataset', robot: null, facet: {}, ds: null };
const SORTS = {
  episodes: [g => g.episodes ?? -1, -1], hours: [g => g.hours ?? -1, -1],
  avg: [g => g.episodes ? g.hours * 3600 / g.episodes : -1, -1], name: [g => g.label.toLowerCase(), 1],
};
const SORT_LABELS = { episodes: 'episodes', hours: 'hours', avg: 'sec / ep', name: 'name' };
const EP_SORTS = { index: [e => e.episode_index, 1], 'len-desc': [e => e.length, -1], 'len-asc': [e => e.length, 1] };
const EP_SORT_LABELS = { index: 'episode #', 'len-desc': 'duration ↓', 'len-asc': 'duration ↑' };
const MAX_CARDS = 240;

function setSortOptions(map, labels, value) {
  $('sort').innerHTML = Object.keys(map).map(k => `<option value="${k}">${labels[k]}</option>`).join('');
  $('sort').value = map[value] ? value : Object.keys(map)[0];
}

async function renderOverview(ds) {
  $('ds-title').textContent = ds.title;
  $('ds-note').textContent = ds.note;
  $('ds-hf').href = ds.link ? ds.link : ds.repo ? `${HFD}/${ds.repo}` : ds.collection ? `https://huggingface.co/collections/${ds.collection}` : `https://huggingface.co/${ds.author}`;
  setSortOptions(SORTS, SORT_LABELS, state.sort);
  $('tasks').innerHTML = '';
  $('stats').innerHTML = '';
  $('more').textContent = '';
  msg(ds.kind === 'merged' && !ds.groups ? 'Loading episode index (cached after the first visit)…' : '…');
  await loadGroups(ds);
  if (state.ds !== ds) return;
  msg('');
  drawOverview(ds);
}

let statsTimer = null;
const scheduleStats = ds => { if (!statsTimer) statsTimer = setTimeout(() => { statsTimer = null; if (state.ds === ds && route.view === 'overview') drawStats(ds); }, 300); };

function drawStats(ds) {
  if (ds.kind === 'shards') {
    const hours = ds.groups.reduce((a, g) => a + (g.hours || 0), 0), shards = ds.groups.reduce((a, g) => a + g.shards.length, 0);
    $('stats').innerHTML = [['batches', fmt(ds.groups.length)], ['shards', fmt(shards)], ['hours', fmt(hours)], ['vendors', fmt(new Set(ds.groups.map(g => g.key.split('/')[0])).size)]]
      .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
    return;
  }
  if (ds.kind === 'previews') {
    $('stats').innerHTML = [['tasks', fmt(ds.groups.length)], ['episodes', fmt(ds.groups.reduce((a, g) => a + g.episodes, 0))], ['robots', fmt(new Set(ds.groups.map(g => g.robot)).size)],
      ['cameras', ds.cams.length], ['fps', ds.fps]].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
    return;
  }
  if (ds.kind === 'mcap') {
    const clips = ds.groups.reduce((a, g) => a + g.episodes, 0), gb = ds.groups.reduce((a, g) => a + g.gb, 0);
    $('stats').innerHTML = [['skills', fmt(ds.groups.length)], ['clips', fmt(clips)], ['TB', (gb / 1e3).toFixed(1)], ['MB / clip', fmt(gb * 1e3 / clips)], ['format', 'MCAP']]
      .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
    return;
  }
  const known = ds.groups.filter(g => g.episodes != null);
  const eps = known.reduce((a, g) => a + g.episodes, 0), frames = known.reduce((a, g) => a + (g.frames || 0), 0);
  const hours = known.reduce((a, g) => a + (g.hours || 0), 0);
  const partial = known.length < ds.groups.length;
  const noun = ds.kind === 'merged' ? 'tasks' : ds.kind === 'folders' ? 'task folders' : 'datasets';
  $('stats').innerHTML = [
    [noun, fmt(ds.groups.length)],
    ['episodes', fmt(eps) + (partial ? '…' : '')], ['hours', hours.toFixed(1) + (partial ? '…' : '')],
    ['frames', frames >= 1e6 ? (frames / 1e6).toFixed(1) + 'M' : fmt(frames)],
    ['sec / ep', eps ? (hours * 3600 / eps).toFixed(1) : '–'],
    ...(partial ? [['stats loaded', `${fmt(known.length)} / ${fmt(ds.groups.length)}`]] : ds.fps ? [['fps', ds.fps]] : []),
  ].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join('');
}

const robotOf = g => g.robot || (g.info ? 'unknown' : null);
const coverOf = (ds, g) => async () => {
  if (ds.kind === 'mcap') return { grab: () => mcapThumb(fileUrl(root(ds.repo), g.first)) };
  if (ds.kind === 'previews') return { url: videoRef(g.root, g.info, { episode_index: 0, length: 0 }, ds.cams[0]).url, t: 1 };
  if (ds.kind === 'shards') { // video files aren't numbered from 000: take the first episode's
    const [info, eps] = await Promise.all([loadInfo(g.root), loadEpisodes(g.root)]);
    const v = eps[0] && videoRef(g.root, info, eps[0], cameras(info)[0]);
    return v && { url: v.url, t: v.from + Math.min(1, (v.to - v.from) / 2) };
  }
  if (ds.kind === 'merged') {
    const ref = videoRef(g.root, g.info, g.eps[0], cameras(g.info)[0]);
    return { url: ref.url, t: ref.from + Math.min(1, (ref.to - ref.from) / 2) };
  }
  if (!g.info) { applyInfo(g, await loadInfo(g.root)); g.repaint?.(); scheduleStats(ds); }
  loadTaskTitle(ds, g);
  const ref = coverRef(g.root, g.info);
  // v3 file numbering doesn't always start at 000: fall back to the first episode's real video file.
  if (ref && isV3(g.info)) ref.fallback = async () => {
    const ep = (await loadEpisodes(g.root))[0];
    const v = ep && videoRef(g.root, g.info, ep, cameras(g.info)[0]);
    return v && { url: v.url, t: v.from + Math.min(1, (v.to - v.from) / 2) };
  };
  return ref;
};

// Robots mode needs every group's info.json (one small read each, cached for a week).
async function loadAllInfo(ds) {
  if (ds.infoLoading || ds.kind === 'merged' || ds.kind === 'mcap' || ds.kind === 'shards' || ds.kind === 'previews') return;
  ds.infoLoading = true;
  for (const g of ds.groups) if (g.gated && !token && !g.info) g.failed = true; // no point asking without a token
  const todo = ds.groups.filter(g => !g.info && !g.failed);
  const worker = async () => {
    while (todo.length) {
      const g = todo.shift();
      try { applyInfo(g, await loadInfo(g.root)); } catch { g.failed = true; }
      if (!ds.redraw) ds.redraw = setTimeout(() => { ds.redraw = null; if (state.ds === ds && route.view === 'overview') drawOverview(ds); }, 400);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
  ds.infoLoading = false;
}

function robotRows(ds) {
  const by = new Map();
  for (const g of ds.groups) {
    const name = g.failed ? (g.gated ? '🔒 gated' : 'unreadable') : robotOf(g) ?? '…';
    let r = by.get(name);
    if (!r) by.set(name, r = { name, label: name, groups: [], episodes: 0, frames: 0, hours: 0, robotKey: true });
    r.groups.push(g);
    r.episodes += g.episodes || 0; r.frames += g.frames || 0; r.hours += g.hours || 0;
  }
  return [...by.values()];
}

// Cards or table rows, one per group (or per robot). item: { label, sub, episodes, hours, gated }
function drawItems(ds, items, { href, cover, rankFrom = 1 }) {
  const box = $('tasks');
  const table = state.view === 'table';
  box.className = table ? 'table' : 'grid';
  box.innerHTML = '';
  const maxH = Math.max(1e-9, ...items.map(g => g.hours || 0));
  const mc = ds.kind === 'mcap';
  const nums = g => ds.kind === 'shards' && !g.robotKey ? ['–', fmt(g.hours), '–'] : ds.kind === 'previews' && !g.robotKey ? [fmt(g.episodes), '–', '–'] : g.episodes == null ? ['…', '…', '…'] : mc ? [fmt(g.episodes), g.gb.toFixed(0), fmt(g.gb * 1e3 / g.episodes)]
    : [fmt(g.episodes), (g.hours || 0).toFixed(1), g.episodes ? ((g.hours || 0) * 3600 / g.episodes).toFixed(0) : '–'];
  let tbody;
  if (table) {
    const cols = [['', null], [state.mode === 'robot' ? 'robot' : mc ? 'skill' : ds.kind === 'shards' ? 'batch' : 'task', 'name'], ['datasets', null], [mc ? 'clips' : 'episodes', 'episodes'], [mc ? 'GB' : 'hours', 'hours'], [mc ? 'MB / clip' : 'sec / ep', 'avg']]
      .filter(([l]) => l !== 'datasets' || state.mode === 'robot');
    box.innerHTML = `<table><thead><tr>${cols.map(([l, k]) => `<th${k ? ` data-sort="${k}" class="${state.sort === k ? 'on' : ''}"` : ''}>${l}</th>`).join('')}</tr></thead><tbody></tbody></table>`;
    box.querySelectorAll('th[data-sort]').forEach(h => h.onclick = () => { $('sort').value = h.dataset.sort; $('sort').onchange(); });
    tbody = box.querySelector('tbody');
  }
  items.forEach((g, i) => {
    const title = ds.kind === 'merged' || ds.kind === 'shards' || g.robotKey ? g.label : label(g.label);
    let el, paint;
    if (table) {
      el = document.createElement('tr');
      el.innerHTML = `<td class="thumb"><img alt=""></td><td>${g.gated ? '🔒 ' : ''}<span class="t">${esc(title)}</span><small></small></td>${g.robotKey ? `<td>${fmt(g.groups.length)}</td>` : ''}<td></td><td></td><td></td>`;
      el.onclick = () => { location.hash = href(g); };
      paint = () => {
        if (g.task) el.querySelector('.t').textContent = g.task;
        el.querySelector('small').textContent = [g.task && g.label, g.sub, !g.robotKey && g.robot].filter(Boolean).join(' · ');
        const c = el.children, n = nums(g), o = c.length - 3;
        n.forEach((v, k) => { c[o + k].textContent = v; });
      };
      tbody.appendChild(el);
    } else {
      el = document.createElement('a');
      el.className = 'card' + (g.key === '*' ? ' all' : '');
      el.href = href(g);
      el.innerHTML = `<div class="cover"><img alt=""><span class="rank">${g.key === '*' ? 'all' : i + rankFrom}</span>${g.gated ? '<span class="lock" title="Gated on Hugging Face">🔒</span>' : ''}<h3 class="t">${esc(title)}</h3></div><div class="info"><p class="sub"></p><p class="nums"></p><i class="bar"></i></div>`;
      paint = () => {
        if (g.task) el.querySelector('.t').textContent = g.task;
        el.querySelector('.sub').textContent = g.robotKey ? `${fmt(g.groups.length)} datasets` : [g.sub, g.robot].filter(Boolean).join(' · ');
        const [e, h, a] = nums(g);
        el.querySelector('.nums').innerHTML = ds.kind === 'shards' ? `<b>${fmt(g.hours)}</b> h · ${g.shards.length} shards` : g.episodes == null ? '…' : mc ? `<b>${e}</b> clips · <b>${h}</b> GB` : `<b>${e}</b> ep · <b>${h}</b> h · ${a} s/ep`;
        el.querySelector('.bar').style.setProperty('--w', g.hours ? (100 * g.hours / maxH).toFixed(1) + '%' : '0');
      };
      box.appendChild(el);
    }
    g.repaint = paint;
    paint();
    lazy(el.querySelector(table ? '.thumb' : '.cover'), cover(g));
  });
}

function drawOverview(ds) {
  drawStats(ds);
  const canRobots = ds.kind === 'folders' || ds.kind === 'repos';
  $('modes').classList.toggle('hidden', !canRobots);
  if (!canRobots) state.mode = 'dataset';
  $('modes').querySelectorAll('a').forEach(a => a.classList.toggle('on', a.dataset.mode === state.mode));
  $('robot-filter').innerHTML = state.robot && state.mode === 'dataset' ? `robot: <b>${esc(state.robot)}</b> <a href="#" title="Clear">✕</a>` : '';
  $('robot-filter').querySelector('a')?.addEventListener('click', e => { e.preventDefault(); state.robot = null; drawOverview(ds); });
  const q = $('search').value.trim().toLowerCase();
  const [key, dir] = SORTS[state.sort] || SORTS.episodes;
  const order = (a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * dir || a.label.localeCompare(b.label); };
  if (state.mode === 'robot') {
    loadAllInfo(ds);
    const rows = robotRows(ds).filter(r => !q || r.name.toLowerCase().includes(q)).sort(order);
    drawItems(ds, rows, {
      href: () => `#/${ds.id}`,
      cover: r => async () => { const g = r.groups.find(x => !x.failed); return g ? coverOf(ds, g)() : null; },
    });
    $('tasks').querySelectorAll(state.view === 'table' ? 'tr' : 'a.card').forEach((el, i) => el.addEventListener('click', e => {
      e.preventDefault(); state.robot = rows[i].name; state.mode = 'dataset'; drawOverview(ds);
    }));
    const done = ds.groups.filter(g => g.info || g.failed).length;
    $('more').textContent = done < ds.groups.length ? `Reading robot types… ${fmt(done)} / ${fmt(ds.groups.length)}` : '';
    return msg(rows.length ? '' : '—');
  }
  const facets = $('facets');
  if (ds.kind === 'merged') drawFacets(facets, ds.groups, g => g.label, g => g.episodes, state.facet, () => drawOverview(ds));
  else facets.classList.add('hidden');
  const rows = ds.groups.filter(g => (!q || g.label.toLowerCase().includes(q) || (g.task || '').toLowerCase().includes(q) || (g.robot || '').toLowerCase().includes(q))
    && (ds.kind !== 'merged' || facetMatch(g.label, state.facet))
    && (!state.robot || (g.failed ? (g.gated ? '🔒 gated' : 'unreadable') : robotOf(g)) === state.robot)).sort((a, b) => (!!(a.gated && !a.info) - !!(b.gated && !b.info)) || order(a, b)); // locked ones last
  const shown = rows.slice(0, MAX_CARDS);
  const withAll = ds.all && !q && !Object.values(state.facet).some(Boolean);
  if (withAll) shown.unshift(ds.all);
  drawItems(ds, shown, { href: g => `#/${ds.id}/${encodeURIComponent(g.key)}`, cover: g => coverOf(ds, g), rankFrom: withAll ? 0 : 1 });
  $('more').textContent = rows.length > MAX_CARDS ? `Showing ${MAX_CARDS} of ${fmt(rows.length)} — search to narrow down.` : '';
  msg(rows.length ? '' : '—');
}

// ---------- group page: episodes ----------
let view = null;
async function renderGroup(ds, key, shard) {
  setSortOptions(EP_SORTS, EP_SORT_LABELS, state.epSort);
  $('back').href = `#/${ds.id}`;
  $('task-title').textContent = key === '*' ? `${ds.title} · all episodes` : ds.kind === 'merged' ? (ds.groups?.find(x => x.key === key)?.label || key) : label(key.split('/').pop());
  $('ep-facets').innerHTML = '';
  $('task-prompt').textContent = '';
  $('task-meta').textContent = '';
  $('episodes').innerHTML = '';
  $('len-hist').innerHTML = '';
  $('pick').classList.add('hidden');
  if (ds.kind === 'mcap') return renderClips(ds, key);
  const v = view = { ds, key, items: [], list: [], shown: 0, bin: null, facet: {} };
  msg('Loading episode index…');
  let r, eps;
  if (ds.kind === 'merged') {
    await loadGroups(ds);
    const g = key === '*' ? ds.all : ds.groups.find(x => x.key === key);
    if (!g) return msg('Unknown task');
    r = g.root; eps = g.eps;
    $('task-title').textContent = key === '*' ? `${ds.title} · all episodes` : g.label;
  } else if (ds.kind === 'shards') {
    await loadGroups(ds);
    const g = ds.groups.find(x => x.key === key);
    if (!g) return msg('Unknown batch');
    const sh = g.shards.includes(shard) ? shard : g.shards[0];
    r = root(ds.repo, g.root.prefix.replace(/[^/]+\/$/, sh + '/'));
    $('task-title').textContent = g.label;
    const pick = $('pick');
    pick.classList.toggle('hidden', g.shards.length < 2);
    pick.innerHTML = `<div class="facet"><b>shard</b>${g.shards.map(n => `<button data-s="${esc(n)}" class="${n === sh ? 'on' : ''}">${esc(n.replace('shard_', ''))}</button>`).join('')}</div>`;
    pick.querySelectorAll('button').forEach(b => b.onclick = () => renderGroup(ds, key, b.dataset.s));
    eps = await loadEpisodes(r);
  } else {
    r = ds.kind === 'previews' ? (await loadGroups(ds)).find(x => x.key === key)?.root : ds.kind === 'folders' ? root(ds.repo, key + '/') : root(key);
    if (!r) return msg('Unknown task');
    eps = await loadEpisodes(r);
  }
  const info = await loadInfo(r);
  if (view !== v) return;
  $('task-hf').href = ds.kind === 'merged' && !ds.prefix ? `${HFD}/${ds.repo}` : treeUrl(r);
  Object.assign(v, { root: r, info, items: eps });
  const tasks = new Set(eps.map(e => e.task).filter(Boolean));
  if (ds.taskTitles && tasks.size) $('task-title').textContent = `${[...tasks][0].trim().replace(/\.$/, '')} · ${key.split('/').pop()}`;
  else if (ds.kind !== 'merged' && tasks.size === 1) $('task-prompt').textContent = `“${[...tasks][0]}”`;
  const secs = eps.reduce((a, e) => a + e.length, 0) / info.fps;
  if (!secs) $('task-meta').textContent = [`${fmt(eps.length)} ep`, `${info.fps} fps`, `${cameras(info).length} cameras`, r.prefix.split('/').at(-2), info.codebase_version].join(' · ');
  else $('task-meta').textContent = [`${fmt(eps.length)} ep`, `${(secs / 3600).toFixed(1)} h`, `${(secs / eps.length).toFixed(1)} s/ep`, `${info.fps} fps`,
    `${cameras(info).length} cameras`, info.robot_type && info.robot_type !== 'unknown' && info.robot_type, `LeRobot ${info.codebase_version}`].filter(Boolean).join(' · ');
  msg('');
  drawEpFacets(v);
  drawLengths(v);
  resetGrid();
}

// A skill of an MCAP dataset: its clips are split over numbered batch folders, one listing each (picked with chips).
async function renderClips(ds, key, batch) {
  const v = view = { ds, key, items: [], list: [], shown: 0, bin: null, facet: {} };
  $('episodes').innerHTML = '';
  await loadGroups(ds);
  const g = ds.groups.find(x => x.key === key);
  if (!g) return msg('Unknown skill');
  if (view !== v) return;
  const b = batch ?? g.batches[0][0];
  const r = root(ds.repo, `${key}/${b}/`);
  $('task-title').textContent = label(g.label);
  $('task-hf').href = treeUrl(r);
  $('task-meta').textContent = [`${fmt(g.episodes)} clips`, `${g.batches.length} batch folder${g.batches.length > 1 ? 's' : ''}`, `${g.gb.toFixed(0)} GB`, 'MCAP · H.264', g.sub].filter(Boolean).join(' · ');
  const chips = $('ep-facets');
  chips.classList.toggle('hidden', g.batches.length < 2);
  chips.innerHTML = g.batches.length < 2 ? '' : `<div class="facet"><b>batch</b>${g.batches.map(([n, c]) =>
    `<button data-b="${esc(n)}" class="${n === b ? 'on' : ''}">${esc(n)} <small>${fmt(c)}</small></button>`).join('')}</div>`;
  chips.querySelectorAll('button').forEach(btn => btn.onclick = () => renderClips(ds, key, btn.dataset.b));
  msg('Listing clips…');
  const files = (await tree(ds.repo, `${key}/${b}`, false)).filter(f => !f.dir && f.path.endsWith('.mcap')).map(f => f.path);
  if (view !== v) return;
  const items = files.map((path, k) => ({ episode_index: k + 1, length: 0, path, task: path.split('/').pop().replace(/\.mcap$/, '') }));
  Object.assign(v, { mcap: true, root: r, info: { fps: 30 }, items });
  msg('');
  resetGrid();
}

const TASK_FACET = [['task', t => t || '(none)']];
function drawEpFacets(v) {
  if (new Set(v.items.map(e => e.task)).size < 2) return $('ep-facets').classList.add('hidden');
  drawFacets($('ep-facets'), v.items, e => e.task, () => 1, v.facet, () => { drawEpFacets(v); resetGrid(); }, TASK_FACET);
}

function drawLengths(v) {
  const fps = v.info.fps, lens = v.items.map(e => e.length / fps);
  if (lens.length < 2 || !lens.some(Boolean)) { $('len-hist').innerHTML = ''; return; }
  let lo = Infinity, hi = -Infinity;
  for (const s of lens) { lo = Math.min(lo, s); hi = Math.max(hi, s); }
  lo = Math.floor(lo); hi = Math.ceil(hi);
  const width = Math.max(1, Math.ceil((hi - lo) / 40));
  const bins = [];
  for (let b = lo; b <= hi; b += width) bins.push({ a: b, z: b + width, n: 0 });
  for (const s of lens) bins[Math.min(bins.length - 1, Math.floor((s - lo) / width))].n++;
  const max = Math.max(...bins.map(b => b.n));
  $('len-hist').innerHTML = `<div class="ph"><b>Episode duration</b><span>${v.bin ? `${v.bin.a}–${v.bin.z} s · click again to clear` : 'click a bar to filter'}</span></div><div class="bars">${bins.map((b, i) =>
    `<button data-i="${i}" class="${v.bin && v.bin.a !== b.a ? 'dim' : ''}" title="${b.a}–${b.z} s · ${b.n} ep" style="--h:${(100 * b.n / max).toFixed(1)}%"></button>`).join('')}</div><div class="axis"><span>${lo}s</span><span>${hi}s</span></div>`;
  $('len-hist').querySelectorAll('.bars button').forEach(btn => btn.onclick = () => {
    const b = bins[+btn.dataset.i];
    v.bin = v.bin && v.bin.a === b.a ? null : b;
    drawLengths(v);
    resetGrid();
  });
}

function filtered() {
  const v = view, q = $('search').value.trim().toLowerCase(), fps = v.info.fps;
  const [key, dir] = EP_SORTS[state.epSort] || EP_SORTS.index;
  return v.items.filter(e => (!q || String(e.episode_index).includes(q) || e.task.toLowerCase().includes(q))
    && (!v.bin || (e.length / fps >= v.bin.a && e.length / fps < v.bin.z)) && facetMatch(e.task, v.facet, TASK_FACET))
    .sort((a, b) => (key(a) - key(b)) * dir || a.episode_index - b.episode_index);
}
function resetGrid() {
  if (!view?.info) return;
  view.list = filtered();
  view.shown = 0;
  $('episodes').innerHTML = '';
  msg(view.list.length ? '' : '—');
  renderMore();
}
function renderMore() {
  const v = view;
  if (!v?.info) return;
  const next = v.list.slice(v.shown, v.shown + 60);
  const cam = cameras(v.info)[0];
  if (v.mcap) {
    next.forEach((ep, k) => {
      const el = document.createElement('button');
      el.className = 'ep';
      el.title = ep.task;
      el.innerHTML = `<div class="cover"><img alt=""></div><code>${ep.episode_index} · ${esc(ep.task.length > 14 ? ep.task.slice(0, 10) + '…' : ep.task)}</code>`;
      const index = v.shown + k;
      el.onclick = () => openMcap(v.list, index);
      $('episodes').appendChild(el);
      lazy(el.querySelector('.cover'), async () => ({ grab: () => mcapThumb(fileUrl(root(v.ds.repo), ep.path)) }));
    });
    v.shown += next.length;
    return;
  }
  const showTask = v.ds.kind === 'merged' && v.key === '*' || new Set(v.items.slice(0, 50).map(e => e.task)).size > 1;
  next.forEach((ep, k) => {
    const el = document.createElement('button');
    el.className = 'ep';
    el.title = ep.task;
    el.innerHTML = `<div class="cover"><img alt="">${ep.length ? `<span class="dur">${(ep.length / v.info.fps).toFixed(0)}s</span>` : ''}</div><code>episode ${ep.episode_index}</code>${showTask && ep.task ? `<p class="ep-task">${esc(ep.task)}</p>` : ''}`;
    const index = v.shown + k;
    el.onclick = () => openEpisode(v.list, index);
    $('episodes').appendChild(el);
    if (cam) lazy(el.querySelector('.cover'), async () => {
      const r = videoRef(v.root, v.info, ep, cam);
      return { url: r.url, t: r.from + Math.min(1, (r.to - r.from) / 2) };
    });
  });
  v.shown += next.length;
  if (v.shown < v.list.length) requestAnimationFrame(() => {
    if (view === v && $('sentinel').getBoundingClientRect().top < innerHeight + 800) renderMore();
  });
}
new IntersectionObserver(es => { if (es[0].isIntersecting && view) renderMore(); }, { rootMargin: '800px' }).observe($('sentinel'));

// ---------- player ----------
const JOINT_COLORS = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#b07aa1', '#76b7b2', '#9c755f', '#edc948', '#ff9da7'];
let session = null;
function closePlayer() {
  const s = session;
  session = null;
  if (!s) return;
  s.closed = true;
  cancelAnimationFrame(s.raf);
  s.player?.close();
  for (const c of s.cams) { c.video.pause(); c.video.removeAttribute('src'); c.video.load(); }
}

async function openEpisode(list, i) {
  const v = view, ep = list[i];
  if (!v || !ep) return;
  closePlayer();
  const info = v.info;
  const s = session = { closed: false, cams: [], dur: ep.length / info.fps, t: 0, playing: false, subtasks: [], state: [] };
  document.querySelector('.pv-charts').classList.toggle('hidden', !info.data_path);
  $('pv-title').textContent = $('task-title').textContent;
  $('pv-instr').textContent = ep.task;
  $('pv-id').textContent = `episode ${ep.episode_index} · ${i + 1} / ${list.length} · ${s.dur.toFixed(1)} s`;
  $('pv-subtask').textContent = '';
  $('pv-subtasks').innerHTML = '';
  $('pv-status').textContent = '…';
  $('pv-cams').innerHTML = '';
  $('pv-prev').disabled = i === 0; $('pv-prev').onclick = () => openEpisode(list, i - 1);
  $('pv-next').disabled = i === list.length - 1; $('pv-next').onclick = () => openEpisode(list, i + 1);
  if (!$('player').open) $('player').showModal();
  const all = cameras(info), shown = state.ds?.hideCams ? all.filter(c => !state.ds.hideCams.test(c)) : all;
  const cams = shown.length ? shown : all, n = cams.length;
  $('pv-cams').style.setProperty('--cols', n <= 3 ? n : n === 4 ? 2 : n <= 6 ? 3 : 4);
  s.cams = cams.map(cam => {
    const fig = document.createElement('figure');
    fig.innerHTML = `<video muted playsinline preload="auto"></video><figcaption>${esc(cam.replace(/^observation\.(images|tactile)\./, '').replace(/_/g, ' '))}</figcaption>`;
    $('pv-cams').appendChild(fig);
    return { cam, fig, video: fig.querySelector('video'), ...videoRef(v.root, info, ep, cam) };
  });
  setupControls(s);
  if (info.data_path) loadFrames(s, v.root, info, ep, v.items);
  const results = await Promise.allSettled(s.cams.map(async c => {
    const sg = await sign(c.url);
    if (s.closed) return;
    c.video.src = sg.url;
    c.video.playbackRate = s.speed;
    await new Promise((res, rej) => {
      c.video.onloadedmetadata = () => {
        if (!ep.length && c.video.duration) { // previews: the length is only known from the video
          s.dur = Math.max(s.dur, c.video.duration); c.to = c.video.duration;
          $('pv-seek').max = String(s.dur); $('pv-total').textContent = fmtTime(s.dur);
          $('pv-id').textContent = `episode ${ep.episode_index} · ${i + 1} / ${list.length} · ${s.dur.toFixed(1)} s`;
        }
        c.video.currentTime = c.from; res();
      };
      c.video.onerror = () => rej(new Error(c.video.error?.code === 4 ? 'codec not supported by this browser' : 'video error'));
    });
  }));
  if (s.closed) return;
  results.forEach((r, k) => { if (r.status === 'rejected') { s.cams[k].fig.dataset.err = r.reason.message; s.cams[k].failed = true; } });
  const bad = results.find(r => r.status === 'rejected');
  $('pv-status').textContent = bad && results.every(r => r.status === 'rejected') ? bad.reason.message : '';
  play(s, true);
  s.raf = requestAnimationFrame(() => tick(s));
}

// An MCAP clip: every video topic decoded onto a canvas, on a clock that waits while frames are still loading.
async function openMcap(list, i) {
  const v = view, ep = list[i];
  if (!v || !ep) return;
  closePlayer();
  const s = session = { closed: false, cams: [], dur: 0, t: 0, playing: false, subtasks: [], state: [] };
  $('pv-title').textContent = $('task-title').textContent;
  $('pv-instr').textContent = '';
  $('pv-id').textContent = `clip ${ep.task} · ${i + 1} / ${list.length}`;
  $('pv-subtask').textContent = '';
  $('pv-subtasks').innerHTML = '';
  $('pv-status').textContent = 'Reading clip index…';
  $('pv-cams').innerHTML = '';
  $('pv-prev').disabled = i === 0; $('pv-prev').onclick = () => openMcap(list, i - 1);
  $('pv-next').disabled = i === list.length - 1; $('pv-next').onclick = () => openMcap(list, i + 1);
  document.querySelector('.pv-charts').classList.add('hidden');
  if (!$('player').open) $('player').showModal();
  try {
    const clip = await openClip(await mcapReadable(fileUrl(root(v.ds.repo), ep.path), true));
    if (s.closed) return;
    s.dur = clip.dur;
    $('pv-id').textContent += ` · ${s.dur.toFixed(1)} s`;
    const n = clip.cams.length;
    $('pv-cams').style.setProperty('--cols', n <= 3 ? n : n === 4 ? 2 : 3);
    const canvases = clip.cams.map(topic => {
      const fig = document.createElement('figure');
      const name = topic.replace(/^\/|\/(sensor|compressed)\b/g, '').replace(/^label\/depth_m\//, 'depth · ').replace(/\//g, ' · ');
      fig.innerHTML = `<canvas></canvas><figcaption>${esc(name)}</figcaption>`;
      $('pv-cams').appendChild(fig);
      return fig.querySelector('canvas');
    });
    s.player = new ClipPlayer(clip, canvases, e => { s.err = e.message; });
    setupControls(s);
    s.player.seek(0);
    s.playing = true;
    s.raf = requestAnimationFrame(() => mcapTick(s));
  } catch (e) {
    if (!s.closed) $('pv-status').textContent = e instanceof GatedError ? (token ? '🔒 no access to this repo yet' : '🔒 gated: add a Hugging Face token') : e.message;
  }
}
function mcapTick(s) {
  if (s.closed) return;
  const now = performance.now(), dt = Math.min(0.5, (now - (s.last || now)) / 1000);
  s.last = now;
  const p = s.player;
  if (s.seekTo != null && now - (s.seekAt || 0) > 120) { p.seek(s.seekTo); s.seekTo = null; s.seekAt = now; }
  const waiting = s.playing && s.seekTo == null && p.ahead(s.t) <= 0 && !p.done;
  if (s.playing && !s.scrubbing && !waiting) {
    s.t = Math.min(s.dur, s.t + dt * s.speed);
    if (s.t >= s.dur) play(s, false);
  }
  p.draw(s.t);
  $('pv-status').textContent = s.err || (waiting ? 'loading…' : '');
  $('pv-play').textContent = s.playing ? '❚❚' : '▶';
  if (!s.scrubbing) $('pv-seek').value = String(s.t);
  $('pv-time').textContent = fmtTime(s.t);
  s.raf = requestAnimationFrame(() => mcapTick(s));
}

// Joint state + optional per-frame subtask labels from the episode's data parquet.
// index -> text from meta/<name>.parquet (or meta/chunk_000/<name>.parquet), e.g. tasks or subtasks, for roots whose
// episode index carries no task strings: the frames then hold task_index / subtask_index.
function lookup(r, name) {
  r.lookups ??= {};
  return r.lookups[name] ??= (async () => {
    for (const path of [`meta/${name}.parquet`, `meta/chunk_000/${name}.parquet`]) {
      let rows;
      try { rows = await readParquet(fileUrl(r, path), () => true); } catch { continue; }
      const cols = Object.keys(rows[0] || {}), key = cols.find(c => c.endsWith('_index')), text = cols.find(c => typeof rows[0][c] === 'string');
      if (key && text) return new Map(rows.map(x => [num(x[key]), x[text]]));
    }
    return new Map();
  })();
}

async function loadFrames(s, r, info, ep, eps = []) {
  try {
    // v3 data files hold many episodes: read only this one's rows (its global range, minus where the file starts).
    let span = {};
    if (ep.dataset_from_index != null) {
      const same = eps.filter(e => e['data/chunk_index'] === ep['data/chunk_index'] && e['data/file_index'] === ep['data/file_index'] && e.dataset_from_index != null);
      const start = same.reduce((a, e) => Math.min(a, e.dataset_from_index), ep.dataset_from_index);
      span = { rowStart: ep.dataset_from_index - start, rowEnd: ep.dataset_to_index - start };
    }
    const rows = (await readParquet(dataUrl(r, info, ep), n => ['episode_index', 'timestamp', 'observation.state', 'subtask', 'task_index', 'subtask_index'].includes(n), span))
      .filter(x => x.episode_index === undefined || num(x.episode_index) === ep.episode_index);
    if (s.closed || !rows.length) return;
    if (!ep.task && rows[0].task_index != null) {
      const t = (await lookup(r, 'tasks')).get(num(rows[0].task_index));
      if (t && !s.closed) $('pv-instr').textContent = ep.task = t;
    }
    if (rows[0].subtask === undefined && rows[0].subtask_index !== undefined) {
      const map = await lookup(r, 'subtasks');
      for (const x of rows) x.subtask = map.get(num(x.subtask_index)) || '';
    }
    if (s.closed) return;
    const t0 = rows[0].timestamp ?? 0;
    s.state = rows.map((x, k) => [x.timestamp != null ? x.timestamp - t0 : k / info.fps, Array.from(x['observation.state'] || [], Number)]);
    let cur = null;
    for (const x of rows) {
      const lab = (x.subtask || '').trim(), t = (x.timestamp ?? 0) - t0;
      if (cur && cur.label === lab) { cur.end = t; continue; }
      cur = { label: lab, start: t, end: t };
      s.subtasks.push(cur);
    }
    s.subtasks = s.subtasks.filter(x => x.label);
    drawSubtasks(s);
    s.dirty = true;
  } catch (e) {
    if (!s.closed) $('pv-subtask').textContent = 'frame data: ' + e.message;
  }
}

function drawSubtasks(s) {
  const box = $('pv-subtasks');
  box.innerHTML = '';
  s.subtasks.forEach((x, i) => {
    const el = document.createElement('button');
    el.className = 'seg' + (i % 2 ? ' alt' : '');
    const end = s.subtasks[i + 1]?.start ?? Math.max(x.end, x.start);
    el.style.left = (100 * x.start / s.dur) + '%';
    el.style.width = (100 * Math.max(0, end - x.start) / s.dur) + '%';
    el.title = `${i + 1}. ${x.label} (${fmtTime(x.start)}–${fmtTime(end)})`;
    el.innerHTML = `<span>${i + 1}. ${esc(x.label)}</span>`;
    el.onclick = () => seek(s, x.start);
    box.appendChild(el);
  });
  s.segEls = [...box.children];
  s.curSeg = undefined;
}

function setupControls(s) {
  s.speed = +$('pv-speed').value || 1;
  $('pv-play').onclick = () => play(s, !s.playing);
  const bar = $('pv-seek');
  bar.max = String(s.dur);
  bar.oninput = () => { s.scrubbing = true; seek(s, +bar.value); };
  bar.onchange = () => { s.scrubbing = false; };
  $('pv-speed').onchange = () => { s.speed = +$('pv-speed').value; s.cams.forEach(c => { c.video.playbackRate = s.speed; }); };
  $('pv-total').textContent = fmtTime(s.dur);
  for (const side of ['left', 'right']) {
    const c = $(`pv-chart-${side}`);
    c.onclick = e => { const r = c.getBoundingClientRect(); seek(s, (e.clientX - r.left) / r.width * s.dur); };
  }
}
function play(s, on) {
  if (on && s.t >= s.dur - 0.05) seek(s, 0);
  s.playing = on;
  for (const c of s.cams) if (!c.failed) on ? c.video.play().catch(() => {}) : c.video.pause();
}
function seek(s, t) {
  s.t = Math.max(0, Math.min(t, s.dur));
  for (const c of s.cams) if (c.video.readyState) c.video.currentTime = c.from + s.t;
  if (s.player) s.seekTo = s.t;
  s.dirty = true;
}
function tick(s) {
  if (s.closed) return;
  const main = s.cams.find(c => !c.failed && c.video.readyState >= 1);
  if (main && !s.scrubbing) {
    s.t = Math.max(0, main.video.currentTime - main.from);
    if (s.t >= s.dur && s.playing) { play(s, false); s.t = s.dur; }
    for (const c of s.cams) {
      if (c === main || c.failed || !c.video.readyState) continue;
      if (Math.abs(c.video.currentTime - (c.from + s.t)) > 0.15) c.video.currentTime = c.from + s.t;
    }
  }
  $('pv-play').textContent = s.playing ? '❚❚' : '▶';
  if (!s.scrubbing) $('pv-seek').value = String(s.t);
  $('pv-time').textContent = fmtTime(s.t);
  if (s.subtasks.length) {
    let cur = -1;
    s.subtasks.forEach((x, i) => { if (x.start <= s.t + 1e-3) cur = i; });
    if (cur !== s.curSeg) {
      s.curSeg = cur;
      s.segEls?.forEach((el, i) => el.classList.toggle('on', i === cur));
      $('pv-subtask').textContent = cur < 0 ? `${s.subtasks.length} subtasks` : `▸ ${cur + 1}/${s.subtasks.length} · ${s.subtasks[cur].label}`;
    }
  }
  const now = performance.now();
  if (s.dirty || now - (s.chartAt || 0) > 80) { drawCharts(s); s.chartAt = now; s.dirty = false; }
  s.raf = requestAnimationFrame(() => tick(s));
}

// Bimanual states (≥12 dims, even) split into two arms; anything else is one chart.
function drawCharts(s) {
  const dims = s.state[0]?.[1].length || 0;
  const split = dims >= 12 && dims % 2 === 0;
  const panes = split ? [['left', 0, dims / 2], ['right', dims / 2, dims / 2]] : [['left', 0, dims]];
  $('pv-chart-right').parentElement.classList.toggle('hidden', !split);
  $('pv-chart-left-label').textContent = split ? 'left arm · state' : 'state';
  document.querySelector('.pv-charts').classList.toggle('single', !split);
  for (const [side, off, n] of panes) {
    const c = $(`pv-chart-${side}`);
    const dpr = devicePixelRatio || 1, w = c.clientWidth * dpr, h = c.clientHeight * dpr;
    if (!w) continue;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    const pad = 4 * dpr;
    for (let j = 0; j < n; j++) {
      let lo = Infinity, hi = -Infinity;
      for (const [, v] of s.state) { lo = Math.min(lo, v[off + j]); hi = Math.max(hi, v[off + j]); }
      if (!Number.isFinite(lo)) continue;
      const floor = 0.15 * Math.max(1, Math.abs(hi)); // a joint that barely moves stays flat instead of plotting noise
      if (hi - lo < floor) { const mid = (hi + lo) / 2; lo = mid - floor / 2; hi = mid + floor / 2; }
      ctx.strokeStyle = JOINT_COLORS[j % JOINT_COLORS.length];
      ctx.lineWidth = 1.4 * dpr;
      ctx.beginPath();
      s.state.forEach(([t, v], k) => {
        const x = t / s.dur * w, y = h - pad - (v[off + j] - lo) / (hi - lo) * (h - 2 * pad);
        k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
    }
    ctx.strokeStyle = '#e15759';
    ctx.lineWidth = 1.5 * dpr;
    const x = s.t / s.dur * w;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
}

document.addEventListener('keydown', e => {
  const s = session;
  if (!s || !$('player').open || e.target.tagName === 'SELECT') return;
  if (e.key === ' ') { e.preventDefault(); play(s, !s.playing); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); seek(s, s.t + (e.shiftKey ? 10 : 2)); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); seek(s, s.t - (e.shiftKey ? 10 : 2)); }
  else if (e.key === 'ArrowDown' || e.key === ']') { e.preventDefault(); $('pv-next').click(); }
  else if (e.key === 'ArrowUp' || e.key === '[') { e.preventDefault(); $('pv-prev').click(); }
});
$('player').addEventListener('close', closePlayer);
$('pv-close').onclick = () => $('player').close();

// ---------- routing, nav, token ----------
for (const d of DATASETS) {
  const a = document.createElement('a');
  a.href = `#/${d.id}`;
  a.dataset.ds = d.id;
  a.textContent = d.short;
  $('nav').appendChild(a);
}

async function route() {
  const [id, ...rest] = location.hash.replace(/^#\/?/, '').split('/');
  const ds = DS[id];
  if (!ds) { location.replace('#/' + DATASETS[0].id); return; }
  const key = rest.length ? decodeURIComponent(rest.join('/')) : '';
  if (state.ds !== ds) { state.robot = null; state.mode = 'dataset'; state.facet = {}; }
  state.ds = ds;
  route.view = key ? 'group' : 'overview';
  $('view-toggle').classList.toggle('hidden', !!key);
  document.title = `${ds.title} · LeRobot Explorer`;
  $('nav').querySelectorAll('a[data-ds]').forEach(a => a.classList.toggle('on', a.dataset.ds === ds.id));
  $('overview').classList.toggle('hidden', !!key);
  $('task').classList.toggle('hidden', !key);
  if (!key) view = null;
  await loadPre(ds);
  if (state.ds !== ds) return;
  try {
    if (key) { await renderGroup(ds, key); scrollTo(0, 0); }
    else await renderOverview(ds);
  } catch (e) {
    if (e instanceof GatedError || e instanceof AuthError) {
      const link = ds.repo ? `${HFD}/${ds.repo}` : key && !key.startsWith('*') ? `${HFD}/${ds.kind === 'repos' ? key : ds.repo}` : 'https://huggingface.co';
      msg(token
        ? `This Hugging Face account has no access to this repo yet. Open it on <a href="${link}" target="_blank" rel="noreferrer">Hugging Face ↗</a>, fill in the short form and agree (approval is instant for most), then reload. Each gated repo is approved separately.`
        : `This dataset is gated. <a href="#" id="ask-token">Add a Hugging Face token</a> (after <a href="${link}" target="_blank" rel="noreferrer">requesting access ↗</a>).`, true);
      $('ask-token')?.addEventListener('click', ev => { ev.preventDefault(); showGate(); });
    } else msg(e.message);
  }
}

function showGate(err) {
  $('gate').classList.remove('hidden');
  $('gate-error').textContent = err || '';
  $('gate-token').focus();
}
$('gate-cancel').onclick = () => $('gate').classList.add('hidden');
$('token-btn').onclick = () => showGate(token ? 'A token is saved. Enter a new one to replace it, or leave empty and Save to remove it.' : '');
$('gate-form').onsubmit = async e => {
  e.preventDefault();
  const value = $('gate-token').value.trim();
  if (!value) { token = null; ls.del('hf_token'); }
  else {
    const prev = token;
    token = value;
    try { await hf(`${HAPI}/whoami-v2`); } catch (err) { token = prev; return showGate(`Token rejected (${err.message})`); }
    ls.set('hf_token', token);
  }
  $('gate-token').value = '';
  $('gate').classList.add('hidden');
  for (const r of roots.values()) { r.infoP = null; r.epsP = null; }
  for (const d of DATASETS) d.groups = null;
  route();
};

$('view-toggle').onclick = () => {
  state.view = state.view === 'table' ? 'grid' : 'table';
  ls.set('lr-view', state.view);
  if (state.ds?.groups) drawOverview(state.ds);
};
$('modes').querySelectorAll('a').forEach(a => a.onclick = e => {
  e.preventDefault();
  state.mode = a.dataset.mode;
  if (state.mode === 'robot') state.robot = null;
  if (state.ds?.groups) drawOverview(state.ds);
});
$('sort').onchange = () => {
  if (route.view === 'group') { state.epSort = $('sort').value; ls.set('lr-ep-sort', state.epSort); resetGrid(); }
  else { state.sort = $('sort').value; ls.set('lr-sort', state.sort); if (state.ds?.groups) drawOverview(state.ds); }
};
let searchTimer;
$('search').oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { route.view === 'group' ? resetGrid() : state.ds?.groups && drawOverview(state.ds); }, 200);
};
addEventListener('hashchange', () => { $('search').value = ''; if ($('player').open) $('player').close(); route(); });
route();
