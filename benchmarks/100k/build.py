#!/usr/bin/env python3
"""Build ~100K-token versions of the reference 40K retrieval prompts.

The reference video's 100K test (benchmark-100k in Barty-Bart/local-ai-resources)
publishes only hashes, not its prompts. Its answer hashes equal the 40K ones,
so its documents ask for the same 24 records and 3 codes in longer documents.
This script approximates that. It does NOT reproduce the reference prompts byte for byte.

For each 40K file it:
  * keeps every original note, the 3 signed decision lines and the closing question;
  * inserts synthetic filler notes, made from the documents' own vocabulary and
    note templates, spread evenly through the gaps between the target blocks;
  * never inserts inside a target block, so each signed decision line still sits
    right before its block;
  * renumbers all notes [0001].. and rewrites the question's three ranges;
  * grows the filler until the chat prompt is at most --tokens tokens (within one note) (as the
    server reports prompt_tokens), measured with the model's tokenizer.json.

The expected answers (refs and targets) are unchanged, so run.py grades the
output exactly as before.

Needs the `tokenizers` package. Splash's bundled Python has it:
  $(brew --prefix incoai/tap/splash)/libexec/python/bin/python3 build.py \
      --bank .../benchmark-40k/files.json --tokenizer .../tokenizer.json
"""
import argparse, hashlib, json, random, re
from pathlib import Path

REC = re.compile(r'^\[(\d{4})\] ')
def vocab(bank):
    """Collect the documents' own words for each slot of the note templates."""
    v = {k: set() for k in ('site', 'place', 'item', 'issue', 'action', 'name', 'task')}
    for d in bank.values():
        for line in d['text'].split('\n'):
            if not REC.match(line):
                continue
            body = REC.sub('', line)
            m = re.match(r'(\w+) / ([\w ]+) / \d+ ([\w ]+)\. Issue was (.+?)\. (\w+) (.+?)\. Follow-up assigned to (\w+) to (.+?)\.$', body)
            if m:
                site, place, item, issue, n1, action, n2, task = m.groups()
                v['site'].add(site); v['place'].add(place); v['item'].add(item)
                v['issue'].add(issue); v['name'] |= {n1, n2}; v['action'].add(action); v['task'].add(task)
    return {k: sorted(s) for k, s in v.items()}


def filler(rng, v):
    """One synthetic note in one of the documents' note styles."""
    g = lambda k: rng.choice(v[k])
    q = rng.randint(2, 70)
    issue = g('issue')
    issue_l = issue[0].lower() + issue[1:]
    style = rng.randrange(4)
    if style == 0:
        return f"{g('site')} / {g('place')} / {q} {g('item')}. Issue was {issue}. {g('name')} {g('action')}. Follow-up assigned to {g('name')} to {g('task')}."
    if style == 1:
        return (f"{g('name')} at {g('site')} wrote, “We had {issue_l}. I {g('action')}. Please ask {g('name')} to "
                f"{g('task')} before we collect the {q} {g('item')} for the {g('place')}.”")
    if style == 2:
        return (f"We expected {q} {g('item')} at the {g('place')} in {g('site')}. The delay was down to {issue_l}. "
                f"{g('name')} {g('action')}, leaving {g('name')} to {g('task')}.")
    return (f"{g('site')}. {g('name')} booked {q} {g('item')} for the {g('place')}. After {issue_l}, "
            f"{g('name')} {g('action')}. The team still needs to {g('task')}.")


def build(doc, n_filler, rng, v):
    """Insert n_filler notes evenly into the gaps outside the target blocks."""
    lines = doc.split('\n')
    header, question = lines[0], lines[-1]
    body = lines[1:-1]
    ranges = [tuple(map(int, r)) for r in re.findall(r'\[(\d{4})\] through \[(\d{4})\]', question)]
    assert len(ranges) == 3
    in_block = lambda i: any(a <= i <= b for a, b in ranges)

    # Insertion slots: before each original note that is outside a target block
    # and does not directly follow a signed decision line, plus the end.
    slots = []
    for idx, line in enumerate(body):
        m = REC.match(line)
        prev_signed = idx > 0 and body[idx - 1].startswith('SIGNED')
        if m and not in_block(int(m[1])) and not prev_signed:
            slots.append(idx)
    slots.append(len(body))
    per_slot = [n_filler // len(slots) + (1 if i < n_filler % len(slots) else 0) for i in range(len(slots))]
    rng.shuffle(per_slot)
    inserts = dict(zip(slots, per_slot))

    out, new_ranges, num = [], {}, 0
    for idx in range(len(body) + 1):
        for _ in range(inserts.get(idx, 0)):
            if idx < len(body) and body[idx].startswith('SIGNED'):
                break
            num += 1
            out.append(f'[{num:04d}] ' + filler(rng, v))
        if idx == len(body):
            break
        line = body[idx]
        m = REC.match(line)
        if m:
            num += 1
            old = int(m[1])
            for a, b in ranges:
                if old == a: new_ranges.setdefault((a, b), [num, None])
                if old == b: new_ranges[(a, b)][1] = num
            out.append(f'[{num:04d}] ' + REC.sub('', line))
        else:
            out.append(line)
    assert num < 10000
    q = question
    for (a, b), (na, nb) in new_ranges.items():
        q = q.replace(f'[{a:04d}] through [{b:04d}]', f'[{na:04d}] through [{nb:04d}]')
    return '\n'.join([header] + out + [q])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', required=True, help='reference benchmark-40k/files.json')
    ap.add_argument('--tokenizer', required=True, help="the model's tokenizer.json")
    ap.add_argument('--tokens', type=int, default=100000, help='target prompt_tokens as the server counts them')
    ap.add_argument('--overhead', type=int, default=23,
                    help='tokens the chat template adds to one user message (prompt_tokens minus raw text tokens; 23 for Qwen4 on Splash)')
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'files-100k.json'))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    count = lambda s: len(tok.encode(s, add_special_tokens=False).ids)

    bank = json.loads(Path(a.bank).read_text())
    v = vocab(bank)
    target = a.tokens - a.overhead
    out = {}
    for key, d in bank.items():
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        base = count(d['text'])
        # Binary-search the filler count: the largest one that stays at or under the target.
        lo, hi = 0, 4000
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            text = build(d['text'], mid, random.Random(seed), v)
            n = count(text)
            if n <= target:
                best, lo = (mid, text, n), mid + 1
            else:
                hi = mid - 1
        mid, text, n = best
        key100 = key.replace('n40', 'n100')
        out[key100] = dict(text=text, sha=hashlib.sha256(text.encode()).hexdigest(),
                           refs=d['refs'], targets=d['targets'], source=key,
                           source_sha=d['sha'], filler_notes=mid, text_tokens=n)
        print(f'{key100}: {base:,} -> {n:,} text tokens (+{mid} filler notes), target {target:,}')
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
