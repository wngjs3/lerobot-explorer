"""Precompute what app.js reads from Hugging Face, so the overview opens without hundreds of requests.

Writes cache/<dataset id>.json: { "_built": iso time, "<cache key>": value, ... }. Episode lists (eps:) are stored as columns. The keys are the same ones
app.js uses for its browser cache (tree:, info:, eps:, repos:, dirs:, task:), so the app just looks them up first.

  HF_TOKEN=... .venv/bin/python tools/build_cache.py [dataset id ...]

The token only needs read access; gated repos the account cannot open are left out (the app then reads them live).
"""
import datetime as dt
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

# Keep in step with DATASETS in app.js.
DATASETS = {
    'droid': dict(kind='merged', repo='lerobot/droid_1.0.1'),
    'oxe': dict(kind='repos', collection='lerobot/open-x-embodiment-68de658d8b544a43be4c6687'),
    'robocoin': dict(kind='repos', author='RoboCOIN'),
    'tacverse': dict(kind='folders', repo='TacVerse/TacVerse', roots=['taccap-g1', 'xtac-umi-g1']),
    'agibot': dict(kind='folders', repo='RomanTHT/AgibotWorld2026-Lerobot3.0', nested=True, task_titles=True,
                   roots=['ImitationLearning/CommercialSpaces', 'ImitationLearning/Home', 'ReinforcementLearning/Home',
                          'ReinforcementLearning/Industry', 'RichInteraction/CommercialSpaces', 'RichInteraction/Home']),
    'bridge': dict(kind='merged', repo='nvidia/BridgeData2_LeRobot_v3'),
    'bridge-train': dict(kind='merged', repo='ZibinDong/bridgedatav2_train'),
}
HFD = 'https://huggingface.co/datasets'
HAPI = 'https://huggingface.co/api'
TOKEN = os.environ.get('HF_TOKEN', '')
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache')
enc = lambda p: '/'.join(urllib.parse.quote(s) for s in p.split('/'))


def http(url, method='GET'):
    for attempt in range(8):
        req = urllib.request.Request(url, method=method, headers={'Authorization': 'Bearer ' + TOKEN} if TOKEN else {})
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 7:
                wait = int((re.search(r';t=(\d+)', e.headers.get('ratelimit') or '') or [0, 60])[1]) + 1
                print(f'  rate limited, waiting {wait}s', flush=True)
                time.sleep(wait)
                continue
            raise
        except urllib.error.URLError:
            if attempt < 7:
                time.sleep(5)
                continue
            raise


def get_json(url):
    return json.load(http(url))


def pages(url):
    out = []
    while url:
        r = http(url)
        out += json.load(r)
        m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get('link') or '')
        url = m and m[1]
    return out


def tree(repo, path, recursive):
    q = '&recursive=true' if recursive else ''
    return [{'path': it['path'], 'dir': it['type'] == 'directory'}
            for it in pages(f'{HAPI}/datasets/{repo}/tree/main/{enc(path)}?limit=1000{q}')]


def file_url(repo, prefix, path):
    return f'{HFD}/{repo}/resolve/main/{enc(prefix + path)}'


def read_parquet(url, pick):
    with tempfile.NamedTemporaryFile(suffix='.parquet', dir=os.environ.get('RISELAB_SCRATCH') or None) as f:
        r = http(url)
        while chunk := r.read(1 << 22):
            f.write(chunk)
        f.flush()
        names = pq.read_schema(f.name).names
        return pq.read_table(f.name, columns=[n for n in names if pick(n)]).to_pylist()


def clean(v):
    if isinstance(v, float):
        return round(v, 4)
    return v


def episodes(repo, prefix, info, cache):
    """Same rows as loadEpisodes() in app.js: episode_index, length, task, and the v3 file-location columns."""
    rows = []
    if str(info.get('codebase_version', '')).startswith('v3'):
        listing = tree(repo, prefix + 'meta/episodes', True)
        cache[f'tree:{repo}:{prefix}meta/episodes:true'] = listing
        files = sorted(f['path'] for f in listing if not f['dir'] and f['path'].endswith('.parquet'))
        for i, path in enumerate(files):
            print(f'  episode index file {i + 1}/{len(files)}', flush=True)
            for x in read_parquet(f'{HFD}/{repo}/resolve/main/{enc(path)}',
                                  lambda n: n in ('episode_index', 'length', 'tasks') or re.match(r'^(data|videos)/', n)):
                t = x.pop('tasks', None)
                o = {'task': str((t[0] if isinstance(t, list) and t else t) or '')}
                o.update({k: clean(v) for k, v in x.items()})
                rows.append(o)
    else:
        for line in http(file_url(repo, prefix, 'meta/episodes.jsonl')).read().decode().splitlines():
            if line.strip():
                x = json.loads(line)
                rows.append({'episode_index': x['episode_index'], 'length': x['length'], 'task': str((x.get('tasks') or [''])[0])})
    return sorted(rows, key=lambda e: e['episode_index'])


def columns(rows):
    """Episode rows as columns, task strings stored once: { cols, tasks, rows: [[...], ...] }. app.js expands it."""
    cols = list(dict.fromkeys(k for r in rows[:1] for k in r)) if rows else []
    tasks, ti = [], {}
    out = []
    for r in rows:
        t = r['task']
        if t not in ti:
            ti[t] = len(tasks)
            tasks.append(t)
        out.append([ti[t] if c == 'task' else r.get(c) for c in cols])
    return {'cols': cols, 'tasks': tasks, 'rows': out}


def try_info(repo, prefix):
    try:
        return get_json(file_url(repo, prefix, 'meta/info.json'))
    except urllib.error.HTTPError as e:
        return e.code


def task_title(repo, prefix, info):
    try:
        if str(info.get('codebase_version', '')).startswith('v3'):
            rows = read_parquet(file_url(repo, prefix, 'meta/tasks.parquet'), lambda n: n == 'task')
            return str((rows[0] if rows else {}).get('task') or '')
        first = http(file_url(repo, prefix, 'meta/tasks.jsonl')).read().decode().split('\n')[0] or '{}'
        return str(json.loads(first).get('task') or '')
    except urllib.error.HTTPError:
        return None


def infos(cache, roots, titles=False):
    """roots: [(repo, prefix)]. Adds info: (and task:) keys; returns how many could not be read."""
    def one(rp):
        repo, prefix = rp
        info = try_info(repo, prefix)
        title = task_title(repo, prefix, info) if titles and isinstance(info, dict) else None
        return rp, info, title
    missing = 0
    with ThreadPoolExecutor(8) as ex:
        for k, ((repo, prefix), info, title) in enumerate(ex.map(one, roots)):
            if isinstance(info, dict):
                cache[f'info:{repo}:{prefix}'] = info
                if title is not None:
                    cache[f'task:{repo}:{prefix}'] = title
            else:
                missing += 1
            if (k + 1) % 100 == 0:
                print(f'  info {k + 1}/{len(roots)}', flush=True)
    return missing


def build(ds_id, d):
    cache = {}
    if d['kind'] == 'merged':
        info = get_json(file_url(d['repo'], '', 'meta/info.json'))
        cache[f"info:{d['repo']}:"] = info
        rows = episodes(d['repo'], '', info, cache)
        cache[f"eps:{d['repo']}:"] = columns(rows)
        note = f'{len(rows):,} episodes'
    elif d['kind'] == 'folders':
        tops = {}
        for top in d['roots']:
            tops[top] = tree(d['repo'], top, False)
            cache[f"tree:{d['repo']}:{top}:false"] = tops[top]
        dirs = [it['path'] for top in d['roots'] for it in tops[top] if it['dir']]
        if d.get('nested'):
            pairs = []
            for p in dirs:
                kids = tree(d['repo'], p, False)
                cache[f"tree:{d['repo']}:{p}:false"] = kids
                if any(k['dir'] and k['path'].endswith('/meta') for k in kids):
                    pairs.append([p, p.split('/')[-1]])
                else:
                    pairs += [[k['path'], ' '.join(k['path'].split('/')[-2:])] for k in kids if k['dir']]
            cache[f'dirs:{ds_id}'] = pairs
            paths = [p for p, _ in pairs]
        else:
            paths = dirs
        missing = infos(cache, [(d['repo'], p + '/') for p in paths], d.get('task_titles', False))
        note = f'{len(paths)} folders, {missing} unreadable'
    else:
        if d.get('collection'):
            items = get_json(f"{HAPI}/collections/{d['collection']}")['items']
            ids = [[i['id'], bool(i.get('gated'))] for i in items if i['type'] == 'dataset']
        else:
            ids = [[x['id'], bool(x.get('gated'))] for x in pages(f"{HAPI}/datasets?author={urllib.parse.quote(d['author'])}&limit=1000")]
        cache[f'repos:{ds_id}'] = ids
        missing = infos(cache, [(i, '') for i, _ in ids])
        note = f'{len(ids)} repos, {missing} unreadable'
    cache['_built'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, ds_id + '.json')
    with open(path, 'w') as f:
        json.dump(cache, f, separators=(',', ':'))
    print(f'{ds_id}: {note}, {os.path.getsize(path) / 1e6:.1f} MB -> {path}', flush=True)


if __name__ == '__main__':
    for ds_id in sys.argv[1:] or DATASETS:
        print(f'== {ds_id}', flush=True)
        build(ds_id, DATASETS[ds_id])
