#!/usr/bin/env python3
"""40K-token retrieval benchmark against a local OpenAI-compatible server.

Reproduces the "benchmark-40k" test from Barty-Bart/local-ai-resources
(youtube/2026-12-20-qwen-4-16gb-mac-mini). That repo publishes the prompt bank
(files.json) and an offline scorer (replay.py) but not the request runner, so
this script sends each prompt the way its README describes: one user message,
temperature 0, max 1,408 output tokens, one generation per file.

Usage:
  python3 run.py --bank path/to/files.json --label splash-5800m
Standard library only.
"""
import argparse, csv, hashlib, json, re, statistics, time, urllib.request, uuid
from collections import Counter
from pathlib import Path

MAX_TOKENS = 1408
PASS_TPS = 40.0


def assess(target, text):
    """Grading logic copied from the reference replay.py."""
    clean = text.strip()
    lines = [s.strip() for s in clean.splitlines() if s.strip()]
    codes = sum(l == k + ' = ' + v for l, (k, v) in zip(lines, target['refs'].items()))
    m = re.search(r'```(?:json)?\s*(.*?)\s*```', clean, re.I | re.S)
    try:
        v = json.loads(m[1] if m else clean[clean.index('['):])
    except (ValueError, IndexError):
        v = None
    ok = isinstance(v, list) and len(v) == 24
    objects = [r for r in (v or []) if type(r) == dict] if isinstance(v, list) else []
    if not ok and v is None:
        for o in re.findall(r'\{[^{}]+\}', text):
            try:
                objects.append(json.loads(o))
            except ValueError:
                pass

    def match(a, b):
        return type(b) == dict and list(b) == list(a) and a == b and all(type(val) == type(b[k]) for k, val in a.items())

    rows_in = (v if isinstance(v, list) else objects) + [None] * 24
    good = [int(match(a, b)) for a, b in zip(target['targets'], rows_in)]

    def sig(q):
        return json.dumps([q.get(k) for k in ('site', 'quantity', 'equipment')], ensure_ascii=False)

    found = sum((Counter(map(sig, target['targets'])) & Counter(map(sig, objects))).values())
    return dict(valid24=ok, codes=codes, rows=sum(good), anywhere=found,
                blocks='/'.join(str(sum(good[i:i + 8])) for i in (0, 8, 16)),
                accurate=bool(ok and sum(good) == 24 and codes == 3))


def stream_chat(url, model, text):
    body = json.dumps({
        'cache_salt': uuid.uuid4().hex,  # a fresh prompt-cache namespace per request: no reuse
        'model': model,
        'messages': [{'role': 'user', 'content': text}],
        'temperature': 0,
        'max_tokens': MAX_TOKENS,
        'stream': True,
        'stream_options': {'include_usage': True},
    }).encode()
    req = urllib.request.Request(url + '/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    first = None
    parts, usage, finish = [], None, None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                usage = chunk['usage']
            for ch in chunk.get('choices') or []:
                piece = (ch.get('delta') or {}).get('content')
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    parts.append(piece)
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
    end = time.perf_counter()
    return ''.join(parts), usage or {}, finish, t0, first, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True, help='files.json from the reference benchmark-40k folder')
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--model', default='unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS')
    ap.add_argument('--label', required=True, help='name for this run, e.g. splash-5800m')
    ap.add_argument('--files', default='7,8,9')
    ap.add_argument('--prefix', default='n40', help="bank key prefix: n40 (40K) or n100 (../100k/files-100k.json)")
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results'))
    a = ap.parse_args()

    bank = json.loads(Path(a.bank).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, answers = [], {}
    for f in a.files.split(','):
        target = bank[f'{a.prefix}-{f}']
        assert hashlib.sha256(target['text'].encode()).hexdigest() == target['sha'], 'prompt hash mismatch'
        print(f'file {f}: sending {len(target["text"]):,} chars ...', flush=True)
        text, usage, finish, t0, first, end = stream_chat(a.url, a.model, target['text'])
        gen = usage.get('completion_tokens', 0)
        reused = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        first_s = (first - t0) if first else None
        stream_tps = (gen - 1) / (end - first) if first and gen > 1 else None
        g = assess(target, text)
        golden = g['accurate'] and finish == 'stop' and reused == 0 and (stream_tps or 0) >= PASS_TPS
        row = dict(label=a.label, file=f, input_tokens=usage.get('prompt_tokens'), reused=reused,
                   generated=gen, reasoning=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                   finish=finish, first_s=round(first_s, 2) if first_s else None,
                   wall_s=round(end - t0, 2), stream_tps=round(stream_tps, 2) if stream_tps else None,
                   rows=g['rows'], codes=g['codes'], valid24=g['valid24'], blocks=g['blocks'],
                   anywhere=g['anywhere'], accurate=g['accurate'], golden='pass' if golden else 'fail',
                   answer_sha256=hashlib.sha256(text.encode()).hexdigest())
        print('  ' + ', '.join(f'{k}={v}' for k, v in row.items() if k not in ('label', 'answer_sha256')), flush=True)
        rows.append(row)
        answers[f'{a.label}-{f}'] = text

    csv_path = out / f'{a.label}.csv'
    with csv_path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f'{a.label}-answers.json').write_text(json.dumps(answers, ensure_ascii=False, indent=1))
    tps = [r['stream_tps'] for r in rows if r['stream_tps']]
    print(f"\n{a.label}: median {statistics.median(tps):.2f} tok/s, "
          f"rows {sum(r['rows'] for r in rows)}/{24 * len(rows)}, "
          f"codes {sum(r['codes'] for r in rows)}/{3 * len(rows)}, "
          f"golden {sum(r['golden'] == 'pass' for r in rows)}/{len(rows)}  -> {csv_path}")


if __name__ == '__main__':
    main()
