"""
scripts/manage_replay_buffer.py
Dynamically replace older saved experience with newer experience.

Usage examples:
  # Replace all old data with new
  python scripts/manage_replay_buffer.py --old data/replay/run1.pkl --new data/replay/run2.pkl

  # Keep at most 30000 transitions, use only 50% of new data
  python scripts/manage_replay_buffer.py \\
      --old data/replay/run1.pkl \\
      --new data/replay/run2.pkl \\
      --max-size 30000 --replace-ratio 0.5

  # Write to a different output path
  python scripts/manage_replay_buffer.py \\
      --old data/replay/run1.pkl \\
      --new data/replay/run2.pkl \\
      --out data/replay/merged.pkl
"""

import argparse
import os
import pickle


def load_pkl(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Buffer file not found: {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    # support both raw list and dict-wrapped format
    return obj["data"] if isinstance(obj, dict) and "data" in obj else obj


def save_pkl(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"data": data}, f)


def merge(old_path, new_path, out_path, max_size, replace_ratio):
    old = load_pkl(old_path) if os.path.exists(old_path) else []
    new = load_pkl(new_path)

    assert 0.0 < replace_ratio <= 1.0, "--replace-ratio must be in (0, 1]"
    assert max_size > 0,               "--max-size must be positive"

    n_new    = max(1, int(len(new) * replace_ratio))
    combined = old + new[-n_new:]     # append tail of new (most recent experience)
    combined = combined[-max_size:]   # enforce size cap, keeping newest

    save_pkl(combined, out_path)
    print(f"  old={len(old)}  new_used={n_new}/{len(new)}  "
          f"final={len(combined)}/{max_size}  → {out_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Replace older replay buffer experience with newer experience.")
    ap.add_argument("--old",           required=True,
                    help="Path to existing buffer .pkl (may not exist for first run)")
    ap.add_argument("--new",           required=True,
                    help="Path to newly collected buffer .pkl")
    ap.add_argument("--out",           default=None,
                    help="Output path (defaults to --old, i.e. in-place update)")
    ap.add_argument("--max-size",      type=int,   default=50_000,
                    help="Maximum number of transitions to retain (default: 50000)")
    ap.add_argument("--replace-ratio", type=float, default=1.0,
                    help="Fraction of new buffer to incorporate, 0 < r ≤ 1 (default: 1.0)")
    args = ap.parse_args()

    out = args.out or args.old
    merge(args.old, args.new, out, args.max_size, args.replace_ratio)


if __name__ == "__main__":
    main()
