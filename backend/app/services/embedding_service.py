"""Text -> dense vector embeddings with a sentence-transformer model.

all-MiniLM-L6-v2 maps text to a 384-dimensional vector such that texts with similar meaning
point in similar directions. Vectors are L2-normalized (length 1), so the cosine similarity
of two embeddings equals their dot product:

    cos(a, b) = (a . b) / (|a| |b|) = a . b        when |a| = |b| = 1
"""

import logging
import threading

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool

    @property
    def model(self) -> SentenceTransformer:
        """Load lazily, so the API starts instantly and tests that don't embed stay fast."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self) -> SentenceTransformer:
        try:
            # Prefer the local HuggingFace cache: no network call at startup.
            model = SentenceTransformer(self.model_name, local_files_only=True)
        except OSError:
            logger.info("Model %s not cached locally; downloading", self.model_name)
            model = SentenceTransformer(self.model_name)
        logger.info(
            "Loaded embedding model %s (dim=%d, max_seq_length=%d tokens)",
            self.model_name,
            model.get_sentence_embedding_dimension(),
            model.max_seq_length,
        )
        return model

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        # MiniLM is symmetric: queries and passages are encoded the same way (no prefixes).
        return self.embed_documents([text])[0]
