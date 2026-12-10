"""Download RayMem and baseline generator weights from Hugging Face Hub.

Examples:
    python scripts/download_weights.py --dir checkpoints
    python scripts/download_weights.py --method raymem depthmem --dir checkpoints
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO_ID = 'Shadow-Weave/RayMem'

WEIGHT_FILES = {
    'raymem': 'raymem.safetensors',
    'nomem': 'nomem.safetensors',
    'depthmem': 'depthmem.safetensors',
    'framelib': 'framelib.safetensors',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-id', default=DEFAULT_REPO_ID, help='Hugging Face model repo id')
    ap.add_argument('--method', nargs='+', choices=['all', *WEIGHT_FILES], default=['all'],
                    help='which weight file(s) to download (default: all)')
    ap.add_argument('--dir', default='checkpoints', help='local target directory (default: checkpoints)')
    ap.add_argument('--revision', default=None, help='optional branch, tag, or commit hash')
    args = ap.parse_args()

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = list(WEIGHT_FILES) if 'all' in args.method else list(dict.fromkeys(args.method))

    for name in selected:
        fname = WEIGHT_FILES[name]
        print(f'Downloading {fname} from {args.repo_id} -> {out_dir / fname} ...', flush=True)
        path = hf_hub_download(
            repo_id=args.repo_id,
            filename=fname,
            revision=args.revision,
            local_dir=str(out_dir),
        )
        print(f'Saved: {path}', flush=True)


if __name__ == '__main__':
    main()
