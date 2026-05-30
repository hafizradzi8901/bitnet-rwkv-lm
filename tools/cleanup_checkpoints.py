"""Delete old rwkv-{N}.pth checkpoints, keeping only the latest N.

Usage:
    python tools/cleanup_checkpoints.py                    # keep last 3 (default)
    python tools/cleanup_checkpoints.py --keep 5
    python tools/cleanup_checkpoints.py --keep 1 --also_init
    python tools/cleanup_checkpoints.py --dry_run          # just print what would be deleted
"""

import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj_dir", default=str(REPO_ROOT / "out" / "bitnet-rwkv7-150m"))
    ap.add_argument("--keep", type=int, default=3,
                    help="How many of the most recent rwkv-N.pth checkpoints to keep")
    ap.add_argument("--also_init", action="store_true",
                    help="Also delete rwkv-init.pth (only needed for re-starting from scratch)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    proj = Path(args.proj_dir)
    if not proj.is_dir():
        raise SystemExit(f"Not a directory: {proj}")

    pat = re.compile(r"^rwkv-(\d+)\.pth$")
    nums = []
    for p in proj.iterdir():
        m = pat.match(p.name)
        if m:
            nums.append((int(m.group(1)), p))
    nums.sort()

    to_delete = [p for _, p in nums[:-args.keep]] if args.keep > 0 else [p for _, p in nums]
    init = proj / "rwkv-init.pth"
    if args.also_init and init.is_file():
        to_delete.append(init)

    if not to_delete:
        print(f"Nothing to delete ({len(nums)} checkpoints, keeping {args.keep}).")
        return

    total = sum(p.stat().st_size for p in to_delete)
    print(f"Will delete {len(to_delete)} files, freeing {total / 1e9:.2f} GB:")
    for p in to_delete:
        print(f"  - {p.name}  ({p.stat().st_size / 1e6:.0f} MB)")

    if args.dry_run:
        print("(dry_run; no files removed)")
        return

    for p in to_delete:
        p.unlink()
    print(f"Done. Kept: {[p.name for _, p in nums[-args.keep:]]}")


if __name__ == "__main__":
    main()
