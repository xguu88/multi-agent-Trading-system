"""CPU/local-files-only embedding providers; lazy, explicit model path."""
from abc import ABC, abstractmethod
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from models.retrieval_candidate import RetrievalError


def validate_vector(vector, *, dimension=None):
    if not isinstance(vector, (list, tuple)) or not 1 <= len(vector) <= 4096:
        raise RetrievalError('EMBEDDING_INVALID_VECTOR')
    if dimension is not None and len(vector) != dimension:
        raise RetrievalError('EMBEDDING_DIMENSION_MISMATCH')
    if any(type(v) not in (float, int) or not isfinite(v) for v in vector):
        raise RetrievalError('EMBEDDING_INVALID_VECTOR')
    norm = sqrt(sum(float(v) ** 2 for v in vector))
    if not norm or not isfinite(norm):
        raise RetrievalError('EMBEDDING_INVALID_VECTOR')
    return [float(v) / norm for v in vector]


def local_model_identity(path):
    path = Path(path).resolve()
    if not path.is_dir():
        raise RetrievalError('LOCAL_MODEL_NOT_FOUND')
    files = sorted(p for p in path.rglob('*') if p.is_file() and p.suffix in
        ('.json', '.safetensors', '.bin', '.txt', '.model'))
    if not any(p.suffix in ('.safetensors', '.bin') for p in files):
        raise RetrievalError('LOCAL_MODEL_WEIGHTS_MISSING')
    digest = sha256()
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return path, digest.hexdigest()


class EmbeddingProvider(ABC):
    model_id: str
    dimension: int

    @abstractmethod
    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


class FakeEmbeddingProvider(EmbeddingProvider):
    """Explicit vectors only; missing fixtures fail, never random/hash vectors."""
    def __init__(self, vectors, *, dimension, error=None):
        self.vectors, self.dimension, self.error = dict(vectors), dimension, error
        self.model_id, self.call_count = 'fake_embedding_fixture', 0

    def embed(self, text):
        self.call_count += 1
        if self.error is not None:
            raise self.error
        if text not in self.vectors:
            raise RetrievalError('EMBEDDING_FIXTURE_MISSING')
        return validate_vector(self.vectors[text], dimension=self.dimension)


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_path, *, batch_size=32, max_seq_length=None, query_prefix=''):
        self.path, self.model_id = local_model_identity(model_path)
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise RetrievalError('EMBEDDING_CONFIG_INVALID')
        if max_seq_length is not None and (type(max_seq_length) is not int or not 1 <= max_seq_length <= 8192):
            raise RetrievalError('EMBEDDING_CONFIG_INVALID')
        if type(query_prefix) is not str or len(query_prefix) > 256:
            raise RetrievalError('EMBEDDING_CONFIG_INVALID')
        self.batch_size, self.max_seq_length, self.query_prefix = batch_size, max_seq_length, query_prefix
        # Encoding options also define the vector space; no mixing same-size models.
        self.model_id = sha256((self.model_id + repr((max_seq_length, query_prefix))).encode()).hexdigest()
        self.model = None
        self.dimension = 0

    def load(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(str(self.path), device='cpu',
                    local_files_only=True, trust_remote_code=False)
                if self.max_seq_length is not None:
                    self.model.max_seq_length = self.max_seq_length
                getter = getattr(self.model, 'get_embedding_dimension', None)
                if getter is None:
                    getter = self.model.get_sentence_embedding_dimension
                self.dimension = int(getter())
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                raise RetrievalError('EMBEDDING_MODEL_LOAD_FAILED') from exc
        return self

    def embed_many(self, texts):
        if not isinstance(texts, list) or len(texts) > 2000 or any(type(t) is not str or not t.strip() or len(t) > 6000 for t in texts):
            raise RetrievalError('EMBEDDING_INPUT_INVALID')
        if not texts:
            return []
        self.load()
        try:
            vectors = self.model.encode(texts, batch_size=self.batch_size,
                normalize_embeddings=True, show_progress_bar=False).tolist()
        except (OSError, ValueError, RuntimeError) as exc:
            raise RetrievalError('RETRIEVAL_EMBEDDING_FAILED') from exc
        if len(vectors) != len(texts):
            raise RetrievalError('EMBEDDING_INVALID_OUTPUT')
        return [validate_vector(v, dimension=self.dimension) for v in vectors]

    def embed(self, text):
        return self.embed_many([text])[0]
