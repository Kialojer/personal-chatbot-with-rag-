import math
import re
from collections import Counter
from io import BytesIO
from uuid import UUID, uuid4

from opentelemetry import trace
from pypdf import PdfReader

from app.config import Settings
from app.providers import AIProvider, ProviderError
from app.schemas import DocumentInfo, Source
from app.store import Chunk, Document, DocumentStore, create_document_store

tracer = trace.get_tracer("document-qa-rag")

MAX_BYTES = 10_000_000
MAX_PAGES = 20
MAX_CHARACTERS = 60_000
MAX_DOCUMENTS = 10
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RRF_K = 60
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u00C0-\u024F\u0600-\u06FF]+")


class DocumentError(Exception):
    def __init__(self, detail: str, status_code: int = 422) -> None:
        super().__init__(detail)
        self.status_code = status_code


def extract_chunks(data: bytes) -> tuple[int, list[tuple[int, str]]]:
    if len(data) > MAX_BYTES:
        raise DocumentError("PDF exceeds 10 MB.", 413)
    if not data.startswith(b"%PDF-"):
        raise DocumentError("Upload a valid PDF.")
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise DocumentError("Encrypted PDFs are not supported.")
        pages = len(reader.pages)
        if not 1 <= pages <= MAX_PAGES:
            raise DocumentError("PDF must contain 1 to 20 pages.")
        chunks: list[tuple[int, str]] = []
        characters = 0
        for number, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            characters += len(text)
            if characters > MAX_CHARACTERS:
                raise DocumentError("PDF exceeds 60,000 extracted characters.")
            start = 0
            while start < len(text):
                end = min(start + CHUNK_SIZE, len(text))
                chunks.append((number, text[start:end]))
                if end == len(text):
                    break
                start = end - CHUNK_OVERLAP
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("PDF could not be read.") from exc
    if not chunks:
        raise DocumentError("PDF has no readable text. Scanned PDFs need OCR first.")
    return pages, chunks


def unit_vector(values: list[float], dimensions: int) -> tuple[float, ...]:
    if len(values) != dimensions or not all(math.isfinite(value) for value in values):
        raise ProviderError("Embedding provider returned an invalid vector.")
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(norm) or norm == 0:
        raise ProviderError("Embedding provider returned an invalid vector.")
    return tuple(value / norm for value in values)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def bm25_scores(
    query: str, chunks: tuple[Chunk, ...], k1: float = 1.5, b: float = 0.75
) -> dict[int, float]:
    """Compute lightweight Okapi BM25 lexical scores for chunks."""
    q_terms = _tokenize(query)
    if not q_terms or not chunks:
        return {}
    tokenized_docs = [_tokenize(chunk.text) for chunk in chunks]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(doc) for doc in tokenized_docs) / max(n_docs, 1)

    df: Counter[str] = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            df[term] += 1

    scores: dict[int, float] = {}
    for chunk, doc_tokens in zip(chunks, tokenized_docs):
        if not doc_tokens:
            continue
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0:
            scores[chunk.chunk_id] = score
    return scores


class RAGService:
    """Document-scoped Hybrid RAG service (Cosine Vector + BM25 RRF)."""

    def __init__(
        self,
        settings: Settings,
        provider: AIProvider,
        store: DocumentStore | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.store = store or create_document_store(settings.database_url.get_secret_value())

    def ingest(self, filename: str, data: bytes) -> DocumentInfo:
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1][:255]
        if not filename.lower().endswith(".pdf"):
            raise DocumentError("Only PDF files are accepted.")
        if self.store.count() >= MAX_DOCUMENTS:
            raise DocumentError("Delete a document before uploading another.", 409)
        pages, passages = extract_chunks(data)
        vectors = self.provider.embed([text for _, text in passages])
        if len(vectors) != len(passages):
            raise ProviderError("Embedding provider returned an unexpected vector count.")
        chunks = tuple(
            Chunk(index, page, text, unit_vector(vector, self.settings.embedding_dimensions))
            for index, ((page, text), vector) in enumerate(zip(passages, vectors), start=1)
        )
        info = DocumentInfo(document_id=uuid4(), filename=filename, pages=pages, chunks=len(chunks))
        if not self.store.save(Document(info, chunks), MAX_DOCUMENTS):
            raise DocumentError("Document capacity reached during upload.", 409)
        return info

    def documents(self) -> list[DocumentInfo]:
        return self.store.list_infos()

    def delete(self, document_id: UUID) -> None:
        if not self.store.delete(document_id):
            raise DocumentError("Document not found.", 404)

    def retrieve(
        self, document_id: UUID, question: str, tenant_id: str = "local-workspace"
    ) -> list[Source]:
        document = self.store.get(document_id)
        if document is None:
            raise DocumentError("Document not found.", 404)
        mode = self.settings.retrieval_mode.strip().lower()
        with tracer.start_as_current_span("rag.vector_retrieval") as span:
            span.set_attribute("rag.tenant_id", tenant_id)
            span.set_attribute("rag.document_id", str(document_id))
            span.set_attribute("rag.top_k", self.settings.top_k)
            span.set_attribute("rag.min_similarity", float(self.settings.min_similarity))
            span.set_attribute("rag.retrieval_mode", mode)

            vectors = self.provider.embed([question])
            if len(vectors) != 1:
                raise ProviderError("Embedding provider returned an unexpected vector count.")
            query = unit_vector(vectors[0], self.settings.embedding_dimensions)

            dense_scores: dict[int, float] = {}
            max_score = 0.0
            for chunk in document.chunks:
                score = sum(a * b for a, b in zip(query, chunk.vector))
                if score > max_score:
                    max_score = score
                if score >= self.settings.min_similarity:
                    dense_scores[chunk.chunk_id] = score

            lexical_scores = bm25_scores(question, document.chunks) if mode == "hybrid" else {}
            span.set_attribute("rag.bm25_hits", len(lexical_scores))

            # Only fuse lexical rank for chunks that pass the semantic similarity gate
            # (keeps deterministic no_context guard intact).
            dense_ranked = sorted(dense_scores.items(), key=lambda item: item[1], reverse=True)
            dense_rank_map = {cid: rank for rank, (cid, _) in enumerate(dense_ranked, start=1)}

            lexical_ranked = sorted(
                ((cid, sc) for cid, sc in lexical_scores.items() if cid in dense_scores),
                key=lambda item: item[1],
                reverse=True,
            )
            lexical_rank_map = {cid: rank for rank, (cid, _) in enumerate(lexical_ranked, start=1)}

            chunk_by_id = {chunk.chunk_id: chunk for chunk in document.chunks}
            scored_ids: list[tuple[float, float, int]] = []
            for cid, cosine_val in dense_scores.items():
                if mode == "hybrid" and cid in lexical_rank_map:
                    rrf = 1.0 / (RRF_K + dense_rank_map[cid]) + 1.0 / (
                        RRF_K + lexical_rank_map[cid]
                    )
                else:
                    rrf = 1.0 / (RRF_K + dense_rank_map[cid])
                scored_ids.append((rrf, cosine_val, cid))

            scored_ids.sort(key=lambda item: (item[0], item[1]), reverse=True)
            hits = [
                Source(
                    chunk_id=chunk_by_id[cid].chunk_id,
                    page=chunk_by_id[cid].page,
                    text=chunk_by_id[cid].text,
                    similarity=round(cosine_val, 6),
                )
                for _, cosine_val, cid in scored_ids[: self.settings.top_k]
            ]

            span.set_attribute("rag.retrieved_chunks", len(hits))
            span.set_attribute("rag.max_similarity_score", round(float(max_score), 6))
            span.set_attribute("rag.low_similarity_fallback", len(hits) == 0)
            return hits
