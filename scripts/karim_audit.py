#!/usr/bin/env python3
"""Independent final-data audit. Standard library only; run from repository root."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def tokens(text):
    return re.findall(r'\w+', normalize(text), flags=re.UNICODE)


def prepare(row, field):
    words = tokens(row[field])
    masks = {}
    for i, word in enumerate(words):
        masks[word] = masks.get(word, 0) | (1 << i)
    return row['id'], words, Counter(words), masks


def lcs(words, masks):
    state = 0
    for word in words:
        combined = masks.get(word, 0) | state
        state = combined & ~(combined - ((state << 1) | 1))
    return state.bit_count()


def maximum_similarity(synth, held, field):
    refs = [prepare(row, field) for row in held if tokens(row[field])]
    postings = defaultdict(list)
    for i, (_, _, counts, _) in enumerate(refs):
        for word in counts:
            postings[word].append(i)
    best, pair, violations = 0.0, None, 0
    for row in synth:
        sid, words, counts, _ = prepare(row, field)
        if not words:
            continue
        candidates = set()
        for word in counts:
            candidates.update(postings.get(word, ()))
        for i in sorted(candidates):
            rid, refwords, refcounts, masks = refs[i]
            denom = len(words) + len(refwords)
            shared = sum(min(n, refcounts.get(w, 0)) for w, n in counts.items())
            # Multiset overlap bounds LCS from above. Keep every possible
            # violation even if a higher maximum has already been found.
            if 2 * shared / denom < min(best, 0.6):
                continue
            score = 2 * lcs(words, masks) / denom
            if score > best:
                best, pair = score, [sid, rid]
            if score >= 0.6:
                violations += 1
    return {'maximum': best, 'ids': pair, 'violations_pairs': violations,
            'nonempty_synth': sum(bool(tokens(row[field])) for row in synth),
            'nonempty_held': len(refs)}


def read(path):
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    fields = {'id', 'category', 'instruction', 'context', 'response', 'source'}
    if not rows or any(set(row) != fields or any(not isinstance(v, str) for v in row.values()) for row in rows):
        raise ValueError(f'Invalid or empty dataset: {path}')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError(f'Duplicate IDs: {path}')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--seeds', type=Path, default=Path('seeds.jsonl'))
    p.add_argument('--output-dir', type=Path, default=Path('results/karim_audit'))
    p.add_argument('--limit', type=int, help='First N synthetic records; never grants full sign-off')
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error('--limit must be positive')
    paths = {name: a.data_dir / (name + '.jsonl') for name in ('train_pool', 'train_real', 'val', 'test', 'train_synth')}
    paths['seeds'] = a.seeds
    data = {name: read(path) for name, path in paths.items()}
    if any(row['source'] != ('synth' if name == 'train_synth' else 'real') for name, rows in data.items() for row in rows):
        raise ValueError('Unexpected source labels')
    pool = {row['id']: row for row in data['train_pool']}
    seed_errors = [row['id'] for row in data['seeds'] if pool.get(row['id']) != row]
    synth = data['train_synth'][:a.limit] if a.limit is not None else data['train_synth']
    results = {}
    for field in ('instruction', 'context'):
        for split in ('val', 'test'):
            results[field + '_' + split] = maximum_similarity(synth, data[split], field)
            print(field, split, results[field + '_' + split], flush=True)
    by_input = defaultdict(list)
    for row in data['train_real']:
        by_input[(normalize(row['instruction']), normalize(row['context']))].append(row)
    pairs, overlap = [], {}
    for split in ('val', 'test'):
        ids, inputs = set(), set()
        for row in data[split]:
            key = normalize(row['instruction']), normalize(row['context'])
            for train in by_input.get(key, ()):
                ids.add(row['id'])
                inputs.add(key)
                pairs.append({'split': split, 'held_id': row['id'], 'train_real_id': train['id'],
                              'same_response': normalize(row['response']) == normalize(train['response'])})
        overlap[split] = {'held_records': len(ids), 'distinct_inputs': len(inputs),
                          'record_pairs': sum(x['split'] == split for x in pairs), 'held_ids': sorted(ids)}
    passed = (a.limit is None and len(synth) == 2000 and 30 <= len(data['seeds']) <= 50
              and not seed_errors and all(x['violations_pairs'] == 0 for x in results.values()))
    report = {'full_audit': a.limit is None, 'passed': passed, 'threshold': 0.6,
              'method': 'ROUGE-L F1; NFKC, casefold, Unicode word tokens; no stemming; same fields; empty text skipped',
              'sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()},
              'synth_count': len(synth), 'seed_count': len(data['seeds']), 'seed_errors': seed_errors,
              'results': results, 'real_input_overlaps': overlap}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / 'leakage_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (a.output_dir / 'overlap_pairs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'held_id', 'train_real_id', 'same_response'])
        writer.writeheader()
        writer.writerows(pairs)
    print('Full sign-off:', passed)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
