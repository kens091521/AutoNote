import os
import hashlib
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS, Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


RAG_DIR = ".rag"


@dataclass
class RagConfig:
    # Base directory; actual index folder becomes <base_dir>/@<embed_model_sanitized>
    # Default to project working directory (can override via RAG_DIR)
    base_dir: str = os.path.abspath(
        os.environ.get(
            "RAG_DIR",
            os.getcwd(),
        )
    )
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    # BERT/HF embedding model; override with HUGGINGFACE_EMBED_MODEL
    embed_model: str = os.environ.get(
        "HUGGINGFACE_EMBED_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    # Vector backend: faiss (default) or chroma
    vector_backend: str = os.environ.get("VECTOR_BACKEND", "faiss").lower()


def _sanitize_model_name(name: str) -> str:
    # Create a filesystem-friendly folder name for the embed model
    return "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name)


class RagStore:
    def __init__(self, config: RagConfig | None = None) -> None:
        self.config = config or RagConfig()
        # Base path example: <base>/<@embed_model>
        self.index_dir = os.path.join(
            self.config.base_dir,
            f"@{_sanitize_model_name(self.config.embed_model)}",
        )
        os.makedirs(self.index_dir, exist_ok=True)
        self.embeddings = HuggingFaceEmbeddings(model_name=self.config.embed_model)
        # Cache of per-source vector stores {source_key: VectorStore}
        self.vs_by_source: dict[str, object] = {}
        # Cache of per-source keywords text (for routing)
        self.keywords_by_source: dict[str, str] = {}

    def _legacy_global_index(self) -> FAISS | None:
        # Backward compatibility: load a legacy single FAISS index if present at the root
        if self.config.vector_backend != "faiss":
            return None
        index_path = os.path.join(self.index_dir, "index.faiss")
        if not os.path.exists(index_path):
            return None
        try:
            return FAISS.load_local(
                self.index_dir,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception:
            return None

    def _source_key(self, source_path: str) -> str:
        # Use a stable hash of the absolute, case-normalized path to avoid collisions
        # such as lecture01(1).pdf and a sanitized name mapping to the same folder.
        try:
            abs_norm = os.path.normcase(os.path.abspath(source_path))
        except Exception:
            abs_norm = source_path
        h = hashlib.md5(abs_norm.encode("utf-8", errors="ignore")).hexdigest()[:8]
        base = os.path.basename(source_path) or "unknown"
        name, _ext = os.path.splitext(base)
        sanitized = _sanitize_model_name(name) or "unknown"
        return f"{sanitized}__{h}"

    def _source_dir(self, source_key: str) -> str:
        return os.path.join(self.index_dir, source_key)

    def _load_source_vs(self, source_key: str):
        src_dir = self._source_dir(source_key)
        if self.config.vector_backend == "faiss":
            index_path = os.path.join(src_dir, "index.faiss")
            if not os.path.exists(index_path):
                return None
            try:
                return FAISS.load_local(
                    src_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                return None
        # chroma
        try:
            if not os.path.isdir(src_dir):
                return None
            return Chroma(
                collection_name=source_key,
                persist_directory=src_dir,
                embedding_function=self.embeddings,
            )
        except Exception:
            return None

    def _save_source(self, source_key: str) -> None:
        vs = self.vs_by_source.get(source_key)
        if vs is None:
            return
        if self.config.vector_backend == "faiss":
            try:
                vs.save_local(self._source_dir(source_key))
            except Exception:
                pass
        else:
            # Chroma persists automatically via persist()
            try:
                vs.persist()
            except Exception:
                pass

    def _load_source_keywords(self, source_key: str) -> str:
        # Attempt to read knowledge.json saved alongside vector store for routing
        # Expected formats supported: list of {"keyword":..., "definition":...} or plain dict/list of strings
        if source_key in self.keywords_by_source:
            return self.keywords_by_source[source_key]
        import json
        src_dir = self._source_dir(source_key)
        json_path = os.path.join(src_dir, "knowledge.json")
        text = ""
        try:
            if os.path.exists(json_path):
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Normalize into a single space-joined string
                items: List[str] = []
                if isinstance(data, list):
                    for it in data:
                        if isinstance(it, dict):
                            k = it.get("keyword") or it.get("term")
                            d = it.get("definition") or it.get("define") or it.get("knowledge")
                            if k:
                                items.append(str(k))
                            if d:
                                items.append(str(d))
                        else:
                            items.append(str(it))
                elif isinstance(data, dict):
                    for k, v in data.items():
                        items.append(str(k))
                        if isinstance(v, (str, int, float)):
                            items.append(str(v))
                        else:
                            try:
                                items.append(str(v))
                            except Exception:
                                pass
                text = " ".join(items)
        except Exception:
            text = ""
        self.keywords_by_source[source_key] = text
        return text

    def _score_sources_by_keywords(self, query: str, max_sources: int = 5) -> List[str]:
        # Very lightweight keyword scoring: count of overlapping tokens after simple normalization
        # Falls back to including sources with empty knowledge at low score
        try:
            import re
            def tokenize(s: str) -> List[str]:
                s = s.lower()
                toks = re.findall(r"[\w\-]+", s)
                return [t for t in toks if len(t) > 1]

            q_tokens = set(tokenize(query))
            scored: List[Tuple[str, int]] = []
            for entry in os.listdir(self.index_dir):
                src_dir = os.path.join(self.index_dir, entry)
                if not os.path.isdir(src_dir):
                    continue
                kw_text = self._load_source_keywords(entry)
                if not kw_text:
                    scored.append((entry, 0))
                    continue
                kw_tokens = set(tokenize(kw_text))
                overlap = len(q_tokens & kw_tokens)
                scored.append((entry, overlap))
            # sort by score desc, then by name for stability
            scored.sort(key=lambda x: (-x[1], x[0]))
            return [name for name, _ in scored[:max_sources]]
        except Exception:
            # Fallback: return up to max_sources directories as-is
            try:
                candidates: List[str] = []
                for entry in os.listdir(self.index_dir):
                    if len(candidates) >= max_sources:
                        break
                    src_dir = os.path.join(self.index_dir, entry)
                    if os.path.isdir(src_dir):
                        candidates.append(entry)
                return candidates
            except Exception:
                return []

    def _add_texts_to_source(self, source_key: str, texts: Sequence[str], metadatas: Sequence[dict] | None = None) -> None:
        texts_list = list(texts)
        if not texts_list:
            return
        vs = self.vs_by_source.get(source_key)
        if vs is None:
            # Create new store for this source
            os.makedirs(self._source_dir(source_key), exist_ok=True)
            if self.config.vector_backend == "faiss":
                vs = FAISS.from_texts(texts_list, self.embeddings, metadatas=metadatas)
            else:
                vs = Chroma.from_texts(
                    texts=texts_list,
                    embedding=self.embeddings,
                    metadatas=metadatas,
                    collection_name=source_key,
                    persist_directory=self._source_dir(source_key),
                )
            self.vs_by_source[source_key] = vs
        else:
            # Append texts
            if self.config.vector_backend == "faiss":
                vs.add_texts(texts_list, metadatas=metadatas)
            else:
                vs.add_texts(texts_list, metadatas=metadatas)
        self._save_source(source_key)

    def split_text(self, text: str) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        return splitter.split_text(text)

    def upsert_document(self, text: str, source_path: str) -> int:
        source_key = self._source_key(source_path)
        # Eager-load if exists so we append rather than overwrite
        if source_key not in self.vs_by_source:
            vs_loaded = self._load_source_vs(source_key)
            if vs_loaded is not None:
                self.vs_by_source[source_key] = vs_loaded
        chunks = self.split_text(text)
        metas = [{"source": source_path, "chunk": i} for i in range(len(chunks))]
        self._add_texts_to_source(source_key, chunks, metadatas=metas)
        return len(chunks)

    def retrieve(self, query: str, k: int | None = None, max_sources: int = 5) -> List[str]:
        # Interpret k as "per-source" top-k to ensure each source folder is searched independently
        per_source_k = k or self.config.top_k
        results: List[str] = []
        # 1) Keyword routing: pick candidate source folders by knowledge.json keywords
        candidates = self._score_sources_by_keywords(query, max_sources=max_sources)
        # 2) Iterate over candidate sources only
        for entry in candidates:
            src_dir = os.path.join(self.index_dir, entry)
            if not os.path.isdir(src_dir):
                continue
            # Load or reuse cached store for this specific source folder
            vs = self.vs_by_source.get(entry)
            if vs is None:
                vs = self._load_source_vs(entry)
                if vs is None:
                    continue
                self.vs_by_source[entry] = vs
            try:
                docs = vs.similarity_search(query, k=per_source_k)
                for d in docs:
                    # Attach provenance: source folder and original file path if present
                    source_path = d.metadata.get("source", "") if hasattr(d, "metadata") else ""
                    labeled = f"[source={entry}] {source_path}\n{d.page_content}"
                    results.append(labeled)
            except Exception:
                continue

        # Include legacy global FAISS index (labeled) if present; treat as an additional source
        try:
            legacy = self._legacy_global_index()
            if legacy is not None:
                docs = legacy.similarity_search(query, k=per_source_k)
                for d in docs:
                    source_path = d.metadata.get("source", "") if hasattr(d, "metadata") else ""
                    labeled = f"[source=_legacy] {source_path}\n{d.page_content}"
                    results.append(labeled)
        except Exception:
            pass

        # Do not globally truncate; callers can slice if needed. Returning all per-source top-k results preserves provenance.
        return results


