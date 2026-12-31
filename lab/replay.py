"""Rebuild a matched R07 job. Plan only unless --execute is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
CASES = ('q07-native16', 'q07-low8', 'q07-mix8', 'q07-wash9')


def read(p):
    return json.loads(p.read_text('utf-8'))


def digest(p):
    with p.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def plan(case):
    table = {r['label']: r for r in read(ROOT / 'experiments/runs.json')}
    run = table[case]
    prompt = ROOT / run['prompt']
    refs = [ROOT / x for x in run['references']]
    manifest = read(ROOT / 'references/index.json')
    if digest(prompt) != run['prompt_sha256'] or any(
            digest(p) != manifest[x]['sha256'] for x, p in zip(run['references'], refs)):
        raise ValueError('Conditioning file changed')
    jobs = [table['q07-low8'], run] if case == 'q07-wash9' else [run]
    return (4 if case == 'q07-native16' else 5), prompt, refs, [r['parameters'] for r in jobs]


def preflight(layout):
    if not __debug__ or sys.platform != 'linux':
        raise RuntimeError('Linux with Python assertions enabled is required')
    if not shutil.which('ffmpeg'):
        raise RuntimeError('ffmpeg missing')
    for name in ('model/base/model.safetensors.index.json', 'model/vae/Wan2.2_VAE.pth',
                 'model/text_encoder/model.safetensors.index.json', 'model/turbo_vae'):
        if not Path(name).exists():
            raise FileNotFoundError(name)
    if layout == 5:
        adapter = read(ROOT / 'weights/dmd2.json')['v3']
        if digest(Path('single_v2') / adapter['filename']) != adapter['sha256']:
            raise RuntimeError('DMD2 v3 hash mismatch')
    expert_files = read(ROOT / 'lab/MAGI-2-INT4.json')['siblings']
    assert len(expert_files) == 36
    for item in expert_files:
        p = Path('model/base') / Path(item['rfilename']).name
        if p.stat().st_size != item['size']:
            raise RuntimeError(f'Expert size mismatch {p}')
    if Path('single_v2/pause').exists():
        raise RuntimeError('Job paused')
    if layout == 5:
        import cudnn
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] <= 93 * 2**30:
        raise RuntimeError('Expose one GPU with more than 93 GiB free')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=CASES)
    p.add_argument('--execute', action='store_true', help='run locally on an already provisioned GPU')
    p.add_argument('--hybrid', action='store_true', help='allow public HF expert reads during sampling')
    p.add_argument('--minutes', type=int, default=120, choices=range(1, 1440), metavar='N')
    p.add_argument('--direct-layout', action='store_true',
                   help='load the final 3 GPU and 5 CPU experts directly (V3 8-step only)')
    p.add_argument('--paired-io', action='store_true', help='Pair streamed experts in hybrid V3 mode')
    args = p.parse_args()
    if args.paired_io and not (args.direct_layout and args.hybrid):
        p.error('--paired-io requires --direct-layout and --hybrid')
    if args.direct_layout and args.case not in ('q07-low8', 'q07-mix8'):
        p.error('--direct-layout requires q07-low8 or q07-mix8')
    layout, prompt, refs, jobs = plan(args.case)
    print(json.dumps(dict(profile=layout, prompt=prompt.name, references=[x.name for x in refs],
                          jobs=jobs, hybrid=args.hybrid, direct_layout=args.direct_layout, paired_io=args.paired_io), ensure_ascii=False, indent=2))
    if not args.execute:
        print('Plan only. No GPU or network calls.')
        return
    if not Path('MAGI-2-INT4.json').is_file():
        raise RuntimeError('Start in lab/ with the model/ directory prepared')
    preflight(layout)
    os.umask(0o077)
    rd = Path('single_v2')
    rd.mkdir(exist_ok=True, mode=0o700)
    if rd.is_symlink() or rd.stat().st_uid != os.getuid() or rd.stat().st_mode & 0o022:
        raise RuntimeError('Use a private working directory')
    os.environ.update(MAGI_LAB_RUN='enabled', MAGI_LAB_LAYOUT=str(layout),
                      MAGI_LAB_PAIRED='1' if args.paired_io else '0',
                      MAGI_LAB_DIRECT='1' if args.direct_layout else '0',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import worker_v2 as w
    import encoder_refs_v2
    from speed_v2 import swap
    w.allow_hybrid = args.hybrid
    key = uuid4().hex
    print('New result directory:', rd / key, flush=True)
    shutil.copyfile(prompt, rd / (key + '.prompt.txt'))
    for i, ref in enumerate(refs):
        shutil.copyfile(ref, rd / f'{key}.ref{i}.png')
    w.atomic(rd / (key + '.meta.json'), dict(refs=2, images=[digest(ref) for ref in refs]))
    (rd / (key + '.start')).write_text(str(time.time()), encoding='ascii')
    swap(w, 3)
    features = encoder_refs_v2.encode(w, dict(id=key, refs=2))
    ticket = hashlib.sha256((key + 'features').encode()).hexdigest()[:32]
    w.atomic(rd / (ticket + '.out'), dict(ok=True, result=features))
    deadline = time.time() + args.minutes * 60
    for cfg in jobs:
        data = dict(cfg, op='predict', id=key, double=True, deadline=deadline,
                    confirm='qphase' if layout == 4 else 'qjoint')
        if layout == 4:
            import qphase_ops as runner
        else:
            import qjoint_ops as runner
        w.torch.cuda.reset_peak_memory_stats()
        report = runner.perform(w, data)
        folder = rd / key / cfg['label']
        print(folder, report, flush=True)
        if not (folder / 'wan.mp4').is_file():
            raise RuntimeError('No full decode. Check timing.json, budget and memory before retrying.')
    w.status('complete')


if __name__ == '__main__':
    main()
