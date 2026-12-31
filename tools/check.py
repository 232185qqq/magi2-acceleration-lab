"""Offline consistency checks. Python 3.11+, standard library only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def j(name):
    return json.loads((ROOT / name).read_text(encoding='utf8'))


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def table(name):
    with (ROOT / 'results' / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check():
    if not __debug__:
        raise ValueError('Disable Python -O')
    for folder in ('lab', 'tools'):
        for py in (ROOT / folder).glob('*.py'):
            compile(py.read_bytes(), py.name, 'exec')
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf8').splitlines():
        expected, path = line.split('  ', 1)
        assert (ROOT / path).resolve().is_relative_to(ROOT) and sha(ROOT / path) == expected, path
    refs = j('references/index.json')
    assert len(refs) == 10
    for path, item in refs.items():
        assert sha(ROOT / path) == item['sha256'], path
    runs = j('experiments/runs.json')
    timing = {r['任务']: r for r in table('timing.csv')}
    assert len(runs) == len(timing) == 37
    assert {r['label'] for r in runs} == set(timing)
    assert sum(r['completed'] for r in runs) == 33
    for r in runs:
        cfg = r['parameters']
        label = r['label']
        assert refs[r['references'][0]]['name'] == '精灵三视图'
        assert refs[r['references'][1]]['name'] == '拱廊水庭'
        assert sha(ROOT / r['prompt']) == r['prompt_sha256']
        assert cfg['label'] == label
        if not r['completed']:
            assert timing[label]['成片秒数'] == '0'
            continue
        m = r['measured']
        assert m['steps'] == cfg['steps'] == len(m['per_step']) == len(m['scales'])
        assert m['seed'] == cfg['seed'] and m['frames'] == 250
        assert m['model'] == cfg['version']
        calculated = m['encoding'] + m['predecode'] + m.get('inherited_seconds', 0) + m['wan_seconds']
        assert abs(calculated - m['wan_total_seconds']) < .001
        assert abs(calculated - float(timing[label]['含编码单解码折算秒'])) < .011, label
    variants = table('variants.csv')
    assert len({v['原片 SHA-256'] for v in variants}) == len(variants) == 206
    assert len({v['底片'] for v in variants}) == 37
    assert len(j('lab/MAGI-2-INT4.json')['siblings']) == 36
    weights = (ROOT / 'weights/MAGI2-16to12-R16-v1.safetensors').read_bytes()
    size = int.from_bytes(weights[:8], 'little')
    header = json.loads(weights[8:8+size])
    assert header.pop('__metadata__')['merged_start_steps'] == '4,7,10,13'
    assert len(header) == 8
    cursor = 0
    for key, tensor in sorted(header.items(), key=lambda kv: kv[1]['data_offsets'][0]):
        shape = [16,24576] if key.endswith('lora_A') else [48,16]
        assert tensor['shape'] == shape and tensor['dtype'] == 'F32'
        start, end = tensor['data_offsets']
        assert start == cursor and end - start == shape[0] * shape[1] * 4
        cursor = end
    assert cursor + size + 8 == len(weights)
    print('OK: 10 references, 9 rounds, 33 completed + 4 incomplete, 206 versions, 8 R16 tensors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--samples', type=Path)
    args = parser.parse_args()
    check()
    if args.samples:
        for name, expected in j('examples/assets.json').items():
            assert sha(args.samples / name) == expected, name
        print('Release video checksums OK')
    if args.cpu:
        tests = ['qclear_test', 'qbank_test', 'qglint_test', 'qguard_test', 'qlayer_test', 'qread_test',
                 'qresidual_test', 'qsplit_test', 'qstripe_test', 'qstripe_hook_test', 'qsanity',
                 'qflow_test --numpy']
        for test in tests:
            name, *flags = test.split()
            subprocess.run([sys.executable, '-B', name + '.py', *flags], cwd=ROOT / 'lab', check=True)
        for case in ('q07-native16', 'q07-low8', 'q07-mix8', 'q07-wash9'):
            subprocess.run([sys.executable, '-B', 'replay.py', case], cwd=ROOT / 'lab',
                           check=True, stdout=subprocess.DEVNULL)
        print(f'OK: {len(tests)} CPU checks and four dry runs')
