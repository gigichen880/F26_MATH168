"""Build the cleaned tag mapping and save it as CSV.

Usage (from the repository root):
    python scripts/clean_tags.py                      # with embeddings if installed
    python scripts/clean_tags.py --no-embeddings
    python scripts/clean_tags.py --min-users 5 --threshold 0.9

Writes:
    outputs/tag_mapping.csv  one row per raw tag: tag -> canonical, category, source
    outputs/tag_keys.csv     one row per normalized key with usage statistics
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import data  # noqa: E402
import embeddings  # noqa: E402
import tag_cleaning  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(data.DEFAULT_DATA_DIR))
    p.add_argument("--out-dir", default=str(ROOT / "outputs"))
    p.add_argument("--min-users", type=int, default=10,
                   help="distinct users needed for a tag to be core (default 10)")
    p.add_argument("--threshold", type=float, default=0.85,
                   help="cosine similarity needed to merge a rare tag (default 0.85)")
    p.add_argument("--no-embeddings", action="store_true",
                   help="skip embedding-based merging of rare tags")
    args = p.parse_args()

    use_emb = not args.no_embeddings
    if use_emb and not embeddings.available():
        print("sentence-transformers not installed; running without embeddings "
              "(pip install sentence-transformers to enable).")
        use_emb = False

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = data.load_clean(args.data_dir)
    mapping, keys = tag_cleaning.build_tag_mapping(
        d, min_users=args.min_users, use_embeddings=use_emb,
        threshold=args.threshold, cache_dir=out / "cache",
    )
    mapping.to_csv(out / "tag_mapping.csv", index=False)
    keys.to_csv(out / "tag_keys.csv")
    print(f"wrote {out / 'tag_mapping.csv'} and {out / 'tag_keys.csv'}")


if __name__ == "__main__":
    main()
