"""Run RayMem or baseline methods on built-in demo trajectories.

Examples:
    python infer.py --list
    python infer.py --method raymem --demo feudal_japan_return_20s
    python infer.py --method raymem --demo all --out outputs/
    python infer.py --method depthmem --demo clothing_store_return_20s

Methods (weights loaded from $RAYMEM_WEIGHTS_DIR, default ./checkpoints):
    raymem     raymem.safetensors    Ray-patch memory (RayMem)
    nomem      nomem.safetensors     No-memory baseline (recent KV window only)
    framelib   framelib.safetensors  2D frame-library baseline (Context-as-Memory retrieval)
    depthmem   depthmem.safetensors  3D depth-addressed memory baseline (DepthMem)
"""
import argparse
import json
from pathlib import Path

from raymem import paths

METHODS = {
    'raymem': ('raymem.safetensors', 'raymem'),
    'nomem': ('nomem.safetensors', 'none'),
    'framelib': ('framelib.safetensors', 'framelib'),
    'depthmem': ('depthmem.safetensors', 'depthmem'),
}


def load_demos():
    manifest = paths.ASSETS / 'demos' / 'demos.json'
    if not manifest.exists():
        raise SystemExit(f'demo manifest not found: {manifest}')
    return json.loads(manifest.read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='list available demos and methods, then exit')
    ap.add_argument('--method', choices=sorted(METHODS), default='raymem')
    ap.add_argument('--demo', action='append', help='demo id (repeatable) or "all"; default: all demos')
    ap.add_argument('--blocks', type=int, default=None, help='override number of 1-second blocks to generate')
    ap.add_argument('--seed', type=int, default=41)
    ap.add_argument('--weights', default=None, help='override the weights file path')
    ap.add_argument('--params', default=None, help='override the memory parameter file (configs/<memory>.json)')
    ap.add_argument('--out', default='outputs')
    ap.add_argument('--shard', default='0/1', help='i/n: run every n-th demo starting at i (multi-GPU)')
    args = ap.parse_args()

    demos = load_demos()
    if args.list:
        print('Methods:')
        for m, (w, mem) in METHODS.items():
            print(f'  {m:10s}  weights={w:22s}  memory={mem}')
        print('\nDemos:')
        for d in demos:
            print(f"  {d['id']:26s}  blocks={d.get('num_blocks', 20):2d}  {d.get('description', '')}")
        return

    if args.demo and 'all' not in args.demo:
        wanted = set(args.demo)
        selected = [d for d in demos if d['id'] in wanted]
        missing = wanted - {d['id'] for d in selected}
        if missing:
            avail = [d['id'] for d in demos]
            raise SystemExit(f'unknown demo id(s): {sorted(missing)}; available: {avail}')
    else:
        selected = demos

    i, n = map(int, args.shard.split('/'))
    selected = selected[i::n]

    from raymem.rollout import Runner
    weights_name, memory = METHODS[args.method]
    weights = Path(args.weights) if args.weights else paths.WEIGHTS_DIR / weights_name
    runner = Runner(weights, memory=memory, params_path=args.params)
    for demo in selected:
        blocks = args.blocks or demo.get('num_blocks', 20)
        dest = Path(args.out) / args.method / demo['id']
        if (dest / 'meta.json').exists():
            print('skip (done)', dest)
            continue
        runner.run(demo, dest, seed=args.seed, num_blocks=blocks)
        print('wrote', dest)


if __name__ == '__main__':
    main()
