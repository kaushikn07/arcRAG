"""
Embedder for NEXUS

Generates embeddings using sentence-transformers (local).
"""

from typing import List, Optional

import os

from tqdm import tqdm

from config import settings

# sentence-transformers (torch) is the default backend. Where torch is not
# installed - a serverless host with a bundle size limit, for example - the
# same MiniLM model runs through onnxruntime instead and produces the same
# 384-dim vectors (verified cosine 1.0 against sentence-transformers).
EMBED_BACKEND = os.getenv("NEXUS_EMBED_BACKEND", "sentence-transformers").lower()


class ONNXEmbedder:
    """all-MiniLM-L6-v2 through onnxruntime; no torch dependency."""

    def __init__(self, model_path: str, tokenizer_path: str):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=256)
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def encode(self, texts, convert_to_numpy: bool = True, normalize_embeddings: bool = True, **kwargs):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        vectors = []
        for text in texts:
            enc = self.tokenizer.encode(text)
            ids = self.np.array([enc.ids], dtype=self.np.int64)
            mask = self.np.array([enc.attention_mask], dtype=self.np.int64)
            types = self.np.zeros_like(ids)
            feeds = {i.name: v for i, v in zip(self.session.get_inputs(), [ids, mask, types])}
            hidden = self.session.run(None, feeds)[0]
            m = mask[..., None].astype(self.np.float32)
            pooled = (hidden * m).sum(1) / self.np.clip(m.sum(1), 1e-9, None)
            if normalize_embeddings:
                pooled = pooled / self.np.clip(self.np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            vectors.append(pooled[0])
        out = self.np.array(vectors)
        if single:
            out = out[0]
        return out if convert_to_numpy else out.tolist()


class Embedder:
    """
    Generate embeddings using local sentence-transformers model.
    
    Uses the configured embedding model (default: all-MiniLM-L6-v2)
    which produces 384-dimensional vectors.
    """

    BATCH_SIZE = 128

    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize the embedder.
        
        Args:
            model_name: Name of the sentence-transformers model
            device: Device to run on ('cpu', 'cuda', etc.)
        """
        self.model_name = model_name or settings.embedding_model
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self):
        """Lazy-load the model (torch, or onnxruntime when torch is unavailable)."""
        if self._model is None:
            backend = EMBED_BACKEND
            if backend == "sentence-transformers":
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError:
                    backend = "onnx"
            if backend == "onnx":
                base = os.getenv("NEXUS_ONNX_DIR", "model")
                self._model = ONNXEmbedder(os.path.join(base, "model.onnx"), os.path.join(base, "tokenizer.json"))
            else:
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress bar
            
        Returns:
            List of 384-dim embedding vectors
        """
        if not texts:
            return []
        
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), self.BATCH_SIZE), desc="Embedding", disable=not show_progress):
            batch = texts[i:i + self.BATCH_SIZE]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            all_embeddings.extend(batch_embeddings.tolist())
        
        return all_embeddings

    def embed_single(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            384-dim embedding vector
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()


# Global embedder instance
_embedder: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """Get the global embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def embed_texts(texts: List[str], **kwargs) -> List[List[float]]:
    """
    Convenience function to embed texts.
    
    Args:
        texts: List of texts to embed
        **kwargs: Additional arguments for Embedder
        
    Returns:
        List of embedding vectors
    """
    embedder = get_embedder()
    return embedder.embed_texts(texts, **kwargs)


def embed_single(text: str) -> List[float]:
    """
    Convenience function to embed a single text.
    
    Args:
        text: Text to embed
        
    Returns:
        Embedding vector
    """
    embedder = get_embedder()
    return embedder.embed_single(text)
