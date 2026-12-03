"""Thin wrapper around sentence-transformers for embedding short tag strings.

sentence-transformers is optional: everything else in the project runs without
it. Install with `pip install sentence-transformers`. The first call downloads
the model (~90 MB for all-MiniLM-L6-v2).
"""

from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def available():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def embed_texts(texts, model_name=DEFAULT_MODEL, cache_path=None, batch_size=256):
    """Return an (n, d) array of L2-normalized embeddings, one row per text.

    If cache_path is given, embeddings are saved there and reused when the
    cached file was built from exactly the same texts and model.
    """
    texts = list(texts)
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=True)
            if str(cached["model"]) == model_name and list(cached["texts"]) == texts:
                return cached["emb"]

    if not available():
        raise ImportError(
            "sentence-transformers is not installed; "
            "run `pip install sentence-transformers` to use embedding steps."
        )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, emb=emb, texts=np.array(texts, dtype=object), model=model_name)
    return emb
