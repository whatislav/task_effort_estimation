"""Модуль семантического поиска по описаниям задач (Sentence-BERT и FAISS)."""

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


class SemanticSimilarityRetriever:
    """Класс индекса семантического поиска по описаниям задач."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Метод создания ретривера с указанной моделью эмбеддингов."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.task_descriptions = None
        self.task_efforts = None
        self.dimension = None
        self.embeddings = None

    def fit(self, descriptions, efforts):
        """Метод построения FAISS-индекса по списку описаний и трудоёмкостей."""
        desc_list = list(descriptions)
        self.task_descriptions = desc_list
        self.task_efforts = np.array(efforts, dtype=np.float32)

        embeddings = self.model.encode(desc_list, show_progress_bar=False)
        embeddings = embeddings.astype(np.float32)
        self.dimension = embeddings.shape[1]
        faiss.normalize_L2(embeddings)
        self.embeddings = embeddings.copy()
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        return self

    def retrieve(self, query, k: int = 5):
        """Метод поиска top-k соседей и их сходств для текстового запроса."""
        query_vec = self.model.encode([query])
        query_vec = query_vec.astype(np.float32)
        faiss.normalize_L2(query_vec)
        distances, indices = self.index.search(query_vec, k)
        return indices[0], distances[0]

    def encode(self, texts):
        """Метод кодирования текстов в L2-нормализованные эмбеддинги."""
        vectors = self.model.encode(list(texts), show_progress_bar=False)
        vectors = vectors.astype(np.float32)
        faiss.normalize_L2(vectors)
        return vectors
