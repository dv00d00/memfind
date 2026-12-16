"""Replay the labelled prompts through `memfind context-hook` and score the gated context.

  hook_replay.py run --prompts P --exe EXE --store S --name N --out O [--parallel 3] -- <hook args>
  hook_replay.py score O1 O2 ...
Score: memory hit@3 = a labelled note among the memory lines; also lines per context and empty contexts.
"""
import argparse, json, ntpath, re, subprocess
from concurrent.futures import ThreadPoolExecutor


def run(a):
    prompts = [json.loads(l) for l in open(a.prompts, encoding='utf-8')]
    extra = [x for x in a.extra if x != '--']

    def one(p):
        event = json.dumps({'hook_event_name': 'UserPromptSubmit', 'prompt': p['prompt'],
                            'session_id': p['id'].split(':')[0], 'transcript_path': ''})
        res = subprocess.run([a.exe, 'context-hook', '--store', a.store, *extra], input=event,
                             capture_output=True, text=True, encoding='utf-8')
        return {'id': p['id'], 'labels': p['labels'], 'before_hook': p['before_hook'], 'out': res.stdout,
                'exit': res.returncode}

    with ThreadPoolExecutor(a.parallel) as pool, open(a.out, 'w', encoding='utf-8') as out:
        for r in pool.map(one, prompts):
            r['name'] = a.name
            out.write(json.dumps(r, ensure_ascii=False) + '\n')


def parse(out):
    if not out.strip():
        return [], []
    ctx = json.loads(out)['hookSpecificOutput']['additionalContext'].split('\n')[1:]
    mem, chat = [], []
    for line in ctx:
        m = re.match(r'\s+[\d.]+\s+(\S+)\s+(.+?\.(?i:md|jsonl(?:\.zst)?))(?::(\d+))? {2,}', line)
        if not m:
            continue
        if m[1] == 'memory':
            mem.append(ntpath.basename(m[2]).lower())
        elif m[3]:
            chat.append(f'{m[2]}:{m[3]}')
    return mem, chat


def score(a):
    runs = {}
    for path in a.results:
        with open(path, encoding='utf-8') as results:
            for line_number, line in enumerate(results, 1):
                r = json.loads(line)
                if exit_code := r.get('exit', 0):
                    raise SystemExit(f"{path}:{line_number}: {r['name']} failed for {r['id']} (exit {exit_code})")
                runs.setdefault(r['name'], {})[r['id']] = r
    names = list(runs)
    ids = sorted(set.intersection(*(set(v) for v in runs.values())))
    base = names[0]
    print(f'{len(ids)} prompts')
    print(f"{'run':26} {'mem hit@3':>9} {'mem lines':>9} {'chat lines':>10} {'empty':>6} {'same as ' + base:>16}")
    for name in names:
        hit = lines = chats = empty = same = 0
        for i in ids:
            r = runs[name][i]
            mem, chat = parse(r['out'])
            hit += any(m in r['labels'] for m in mem[:3])
            lines += len(mem)
            chats += len(chat)
            empty += not r['out'].strip()
            same += r['out'] == runs[base][i]['out']
        n = len(ids)
        print(f'{name:26} {hit / n:9.3f} {lines / n:9.2f} {chats / n:10.2f} {empty:6d} {same:16d}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    for k in ('prompts', 'exe', 'store', 'name', 'out'):
        r.add_argument('--' + k)
    r.add_argument('--parallel', type=int, default=3)
    r.add_argument('extra', nargs=argparse.REMAINDER)
    s = sub.add_parser('score'); s.add_argument('results', nargs='+')
    a = ap.parse_args()
    {'run': run, 'score': score}[a.cmd](a)
