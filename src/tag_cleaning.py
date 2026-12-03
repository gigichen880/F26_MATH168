"""Clean the Last.fm tag vocabulary (workflow step 1).

Pipeline (all standalone functions; `build_tag_mapping` runs them in order):

1. normalize_key        "Post-Rock", "post rock", "postrock"  -> key "postrock"
2. group_tags           group raw tags by key, merge simple plurals, count users
3. classify_key         genre / opinion / facet_* / artist_name, via word lists
4. core selection       keys used by >= min_users distinct users are "core"
5. merge_tail_by_embedding (optional) map each rare genre-like key to its
                        nearest core key if cosine similarity >= threshold

Nothing here looks at which artists a tag was applied to, apart from the
artist-name check (a tag that is literally an artist's name), so the cleaned
vocabulary is independent of the artist clustering done later.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. String normalization
# --------------------------------------------------------------------------

_AND_PATTERNS = [
    (re.compile(r"['’`]n['’`]"), " and "),        # rock'n'roll
    (re.compile(r"\s+['’`]?n['’`]?\s+"), " and "),  # rock n roll, drum 'n' bass
    (re.compile(r"&"), " and "),                     # r&b, drum & bass
]
_NON_WORD = re.compile(r"[\W_]+")

# Hand-picked aliases between normalized keys (applied after normalization).
KEY_ALIASES = {
    "randb": "rnb",
    "rhythmnblues": "rnb",
    "hiphopmusic": "hiphop",
    "eletronic": "electronic",
    "electronicmusic": "electronic",
    "independent": "indie",
}


def normalize_key(raw):
    """Map a raw tag string to a comparison key.

    Lowercases, unifies '&' / "'n'" to 'and', then removes all spaces,
    hyphens and punctuation, so spelling variants collapse to one key.
    Returns '' for tags with no letters or digits (e.g. '<3').
    """
    s = unicodedata.normalize("NFKC", str(raw)).lower().strip()
    for pat, rep in _AND_PATTERNS:
        s = pat.sub(rep, s)
    key = _NON_WORD.sub("", s)
    return KEY_ALIASES.get(key, key)


def display_form(raw):
    """Readable version of a tag: lowercase, single spaces."""
    return " ".join(str(raw).lower().split())


# --------------------------------------------------------------------------
# 2. Grouping raw tags by key
# --------------------------------------------------------------------------

# Keys ending in "s" that must not be singularized.
_PLURAL_PROTECT = {"blues", "bass", "jazz", "news", "chaos", "rhapsodies", "trance"}


def _plural_aliases(keys):
    """{plural_key: singular_key} for pairs like 'femalevocalists'/'femalevocalist'."""
    keys = set(keys)
    out = {}
    for k in keys:
        if (
            len(k) > 3
            and k.endswith("s")
            and not k.endswith(("ss", "us", "is"))
            and k not in _PLURAL_PROTECT
            and k[:-1] in keys
        ):
            out[k] = k[:-1]
    return out


def group_tags(tags, tag_events):
    """Assign every raw tag a key and compute usage statistics.

    Returns (tag_table, key_table):
      tag_table: one row per raw tagID, with its key and own usage counts.
      key_table: one row per key, with combined usage over all raw variants
                 and a display name (the most-used raw variant).
    """
    t = tags.copy()
    t["key"] = t["tagValue"].map(normalize_key)

    # Merge plural/singular keys onto whichever form is more common.
    raw_users = tag_events.groupby("tagID")["userID"].nunique()
    t["n_users"] = t["tagID"].map(raw_users).fillna(0).astype(int)
    key_users = t.groupby("key")["n_users"].sum()
    for plural, singular in _plural_aliases(t["key"].unique()).items():
        src, dst = (plural, singular) if key_users[singular] >= key_users[plural] else (singular, plural)
        t.loc[t["key"] == src, "key"] = dst

    ev = tag_events.merge(t[["tagID", "key"]], on="tagID")
    stats = ev.groupby("key").agg(
        n_users=("userID", "nunique"),
        n_artists=("artistID", "nunique"),
        n_events=("userID", "size"),
    )
    display = (
        t.sort_values("n_users", ascending=False)
        .drop_duplicates("key")
        .set_index("key")["tagValue"]
        .map(display_form)
    )
    n_variants = t[t["n_users"] > 0].groupby("key").size()

    keys = stats.join(display.rename("display")).join(n_variants.rename("n_variants"))
    keys = keys.sort_values("n_users", ascending=False)
    keys.index.name = "key"
    return t.rename(columns={"tagValue": "tag"}), keys


# --------------------------------------------------------------------------
# 3. Classifying keys (genre vs. everything else)
# --------------------------------------------------------------------------
# All entries are *normalized keys* (lowercase, no spaces or punctuation).

OPINION = {
    "", "awesome", "favorite", "favourite", "favorites", "favourites", "myfavorite",
    "myfavourite", "seenlive", "love", "loved", "lovely", "sexy", "beautiful",
    "amazing", "legend", "legends", "epic", "hot", "cool", "cute", "sweet", "fun",
    "perfect", "catchy", "guiltypleasure", "guiltypleasures", "loveatfirstlisten",
    "best", "good", "great", "genius", "brilliant", "masterpiece", "gorgeous",
    "wonderful", "nice", "checkout", "albumsiown", "live", "cover", "covers",
    "remix", "remixes", "diva", "divas", "classics", "gay", "favoritesongs",
    "favouritesongs", "favoriteartists", "favouriteartists", "under2000listeners",
    "spotify", "fuckingawesome", "sex", "hit", "classic", "thebest", "loveit",
    "bestsongever", "bitch", "music", "wanttoseelive", "addictive", "god",
    "greatlyrics", "underrated", "bside", "icon", "idol", "amazingvoice",
    "powerful", "new", "queenofpop", "kingofpop", "girlpower", "notemo", "duet",
    "composer", "political", "talented", "unique", "fantastic", "overrated",
}

# TV shows, films, seasons: about context, not musical style.
MEDIA = {"americanidol", "glee", "gossipgirl", "twilight", "disney", "christmas",
         "hannahmontana", "highschoolmusical", "guitarhero", "videogame"}

PLACE = {
    "british", "uk", "unitedkingdom", "english", "england", "american", "usa",
    "brazilian", "brasil", "brazil", "brasileiro", "french", "france", "francais",
    "german", "germany", "deutsch", "swedish", "sweden", "canadian", "canada",
    "australian", "australia", "japanese", "japan", "russian", "russia",
    "icelandic", "iceland", "irish", "ireland", "spanish", "spain", "espanol",
    "italian", "italy", "italiano", "polish", "poland", "polski", "finnish",
    "finland", "suomi", "norwegian", "norway", "danish", "denmark", "dutch",
    "netherlands", "belgian", "belgium", "korean", "korea", "mexican", "mexico",
    "argentina", "argentine", "argentinian", "scottish", "scotland", "welsh",
    "greek", "greece", "portuguese", "portugal", "turkish", "turkey", "israeli",
    "chinese", "china", "swiss", "austrian", "austria", "hungarian", "czech",
    "ukrainian", "african", "european", "scandinavian", "nordic", "newzealand",
    "chilean", "colombian", "cuban", "jamaican", "indian", "nyc", "newyork",
    "london", "manchester", "seattle", "california", "californian",
}

VOICE = {
    "femalevocalist", "malevocalist", "female", "male", "femalevocal", "malevocal",
    "femalevoice", "malevoice", "vocalist", "vocal", "vocals", "femalesinger",
    "malesinger", "femalefronted", "girlband", "boyband", "girlgroup",
}

INSTRUMENT = {
    "piano", "guitar", "guitars", "violin", "cello", "saxophone", "sax", "drums",
    "bassguitar", "acousticguitar", "strings", "harp", "flute", "trumpet", "organ",
    "instrumental", "acoustic",
}

MOOD = {
    "sad", "happy", "melancholy", "melancholic", "chill", "chilled", "romantic",
    "party", "dark", "atmospheric", "mellow", "ethereal", "energetic", "relaxing",
    "relax", "calm", "angry", "aggressive", "emotional", "dreamy", "uplifting",
    "upbeat", "nostalgic", "peaceful", "haunting", "moody", "soothing", "intense",
    "groovy", "sensual", "sleep", "study", "workout", "driving", "summer",
    "winter", "rain", "night", "funny", "crazy", "weird", "depressing",
    "melodic", "lovesong",
}

_ERA = re.compile(r"^((19|20)?\d0s|(19|20)\d\d|oldies|oldschool)$")
_HAS_LETTER = re.compile(r"[^\W\d_]")


def _in(key, words):
    """Membership test that also accepts a plural form ('boybands' ~ 'boyband')."""
    return key in words or (key.endswith("s") and key[:-1] in words)


def classify_key(key, artist_name_keys=frozenset()):
    """Return the category of a normalized key."""
    if _ERA.match(key):
        return "facet_era"
    if not _HAS_LETTER.search(key) or _in(key, OPINION):  # '<3', '', 'awesome'
        return "opinion"
    if _in(key, PLACE):
        return "facet_place"
    if _in(key, VOICE):
        return "facet_voice"
    if _in(key, INSTRUMENT):
        return "facet_instrument"
    if _in(key, MOOD):
        return "facet_mood"
    if _in(key, MEDIA):
        return "facet_media"
    if key in artist_name_keys:
        return "artist_name"
    return "genre"


# Genre words that happen to also be the name of some artist in the dataset.
ARTIST_NAME_WHITELIST = {
    "rock", "pop", "metal", "jazz", "soul", "funk", "punk", "disco", "house",
    "techno", "trance", "ambient", "blues", "country", "reggae", "ska", "emo",
    "grunge", "garage", "industrial", "gothic", "electronic", "classical",
    "hardcore", "folk", "indie", "dance", "lounge", "dub", "noise", "minimal",
    "world", "latin", "christian", "soundtrack", "experimental", "electro",
}


def artist_name_keys(artists, user_artists, min_listeners=20):
    """Normalized keys of artist names with at least `min_listeners` listeners.

    Used to catch tags that are just an artist's name ('britney spears').
    """
    listeners = user_artists.groupby("artistID")["userID"].nunique()
    popular = artists[artists["id"].map(listeners).fillna(0) >= min_listeners]
    keys = {normalize_key(n) for n in popular["name"]}
    return frozenset(keys - ARTIST_NAME_WHITELIST)


# --------------------------------------------------------------------------
# 5. Embedding-based merge of rare keys into core keys
# --------------------------------------------------------------------------

def merge_tail_by_embedding(tail_texts, core_texts, threshold=0.85,
                            model_name=None, cache_dir=None):
    """For each tail text, find the most similar core text.

    Returns a DataFrame indexed like tail_texts with columns
    `nearest_core` (index into core_texts), `similarity`, `accepted`.
    """
    from embeddings import DEFAULT_MODEL, embed_texts

    model_name = model_name or DEFAULT_MODEL
    cache = lambda name: None if cache_dir is None else f"{cache_dir}/{name}.npz"
    core_emb = embed_texts(core_texts, model_name, cache_path=cache("emb_core"))
    tail_emb = embed_texts(tail_texts, model_name, cache_path=cache("emb_tail"))

    nearest = np.empty(len(tail_texts), dtype=int)
    sim = np.empty(len(tail_texts), dtype=np.float32)
    for start in range(0, len(tail_texts), 4096):
        s = tail_emb[start:start + 4096] @ core_emb.T
        nearest[start:start + 4096] = s.argmax(axis=1)
        sim[start:start + 4096] = s.max(axis=1)

    return pd.DataFrame(
        {"nearest_core": nearest, "similarity": sim, "accepted": sim >= threshold},
        index=pd.Index(list(tail_texts), name="tail"),
    )


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------

def build_tag_mapping(data, min_users=10, use_embeddings=True, threshold=0.85,
                      model_name=None, cache_dir=None, verbose=True):
    """Run the whole tag-cleaning pipeline.

    Parameters
    ----------
    data : dict from data.load_clean()
    min_users : a key is "core" if at least this many distinct users used it
    use_embeddings : merge rare genre-like keys into core keys by embedding
                     similarity (needs sentence-transformers)
    threshold : minimum cosine similarity for an embedding merge

    Returns (mapping, keys):
      mapping : one row per raw tagID with columns
                tagID, tag, key, canonical, category, source, similarity
                - canonical: the cleaned tag this raw tag counts as (NaN if dropped)
                - category:  genre / opinion / facet_* / artist_name / dropped / unused
                - source:    core / tail_kept / embedding / none
      keys    : one row per normalized key with usage stats and its category
    """
    tag_table, keys = group_tags(data["tags"], data["tag_events"])
    names = artist_name_keys(data["artists"], data["user_artists"])
    keys["category"] = [classify_key(k, names) for k in keys.index]
    keys["is_core"] = keys["n_users"] >= min_users

    keys["canonical"] = np.where(keys["is_core"], keys["display"], None)
    keys["source"] = np.where(keys["is_core"], "core", "none")
    keys["similarity"] = np.nan

    # Rare keys that are clearly not genres (eras, places, ...) keep their own
    # name and category; they are excluded from the genre matrix anyway.
    tail_nongenre = ~keys["is_core"] & (keys["category"] != "genre")
    keys.loc[tail_nongenre, "canonical"] = keys.loc[tail_nongenre, "display"]
    keys.loc[tail_nongenre, "source"] = "tail_kept"

    tail_genre = ~keys["is_core"] & (keys["category"] == "genre")
    if use_embeddings and tail_genre.any():
        core = keys[keys["is_core"]]
        res = merge_tail_by_embedding(
            keys.loc[tail_genre, "display"].tolist(), core["display"].tolist(),
            threshold=threshold, model_name=model_name, cache_dir=cache_dir,
        )
        idx = keys.index[tail_genre]
        target = core.iloc[res["nearest_core"].to_numpy()]
        keys.loc[idx, "similarity"] = res["similarity"].to_numpy()
        acc = res["accepted"].to_numpy()
        keys.loc[idx[acc], "canonical"] = target["display"].to_numpy()[acc]
        keys.loc[idx[acc], "category"] = target["category"].to_numpy()[acc]
        keys.loc[idx[acc], "source"] = "embedding"

    unmatched = keys["canonical"].isna()
    keys.loc[unmatched, "category"] = "dropped"

    mapping = tag_table[["tagID", "tag", "key"]].join(
        keys[["canonical", "category", "source", "similarity"]], on="key"
    )
    mapping["category"] = mapping["category"].fillna("unused")
    mapping["source"] = mapping["source"].fillna("none")

    if verbose:
        _report(keys, mapping, min_users, use_embeddings)
    return mapping, keys


def _report(keys, mapping, min_users, use_embeddings):
    print(f"raw tags: {len(mapping):,} | used: {(mapping.category != 'unused').sum():,} "
          f"| normalized keys: {len(keys):,} | core keys (>= {min_users} users): "
          f"{keys.is_core.sum():,}")
    print("core keys by category:", keys[keys.is_core].category.value_counts().to_dict())
    if use_embeddings:
        print(f"rare keys merged by embedding: {(keys.source == 'embedding').sum():,}")
    genre = mapping[mapping.category == "genre"]
    print(f"final genre vocabulary: {genre.canonical.nunique():,} tags "
          f"(from {len(genre):,} raw tags)")


def apply_mapping(tag_events, mapping, categories=("genre",)):
    """Attach `canonical`/`category` to tag events and keep the given categories."""
    ev = tag_events.merge(mapping[["tagID", "canonical", "category"]], on="tagID")
    return ev[ev["category"].isin(categories)].reset_index(drop=True)
