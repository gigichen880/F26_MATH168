"""Load and sanity-clean the HetRec 2011 Last.fm 2K dataset (workflow step 0)."""

from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "hetrec2011-lastfm-2k"

# Tag events dated before this year are bogus (a handful from 1956/1957/1979).
MIN_VALID_YEAR = 2005


def load_raw(data_dir=DEFAULT_DATA_DIR):
    """Read every .dat file as-is. Returns a dict of DataFrames."""
    d = Path(data_dir)
    read = lambda name, **kw: pd.read_csv(d / name, sep="\t", **kw)
    return {
        "artists": read("artists.dat"),
        # tags.dat is Latin-1, not UTF-8 (e.g. "tropicália").
        "tags": read("tags.dat", encoding="latin-1"),
        "user_artists": read("user_artists.dat"),
        "user_friends": read("user_friends.dat"),
        "tag_events": read("user_taggedartists.dat"),
    }


def load_clean(data_dir=DEFAULT_DATA_DIR, verbose=True):
    """Load the data and fix the known problems in the tagging table.

    - drops tag events whose artist is missing from artists.dat
    - drops tag events dated before MIN_VALID_YEAR
    """
    data = load_raw(data_dir)
    ev = data["tag_events"]
    n0 = len(ev)

    missing_artist = ~ev["artistID"].isin(data["artists"]["id"])
    bad_year = ev["year"] < MIN_VALID_YEAR
    ev = ev[~missing_artist & ~bad_year].reset_index(drop=True)

    if verbose:
        print(
            f"tag events: {n0:,} -> {len(ev):,} "
            f"(dropped {missing_artist.sum():,} with unknown artist, "
            f"{(bad_year & ~missing_artist).sum():,} with year < {MIN_VALID_YEAR})"
        )
    data["tag_events"] = ev
    return data
