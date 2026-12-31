"""RAG pipeline: document preprocessing -> chunking -> Gemini embeddings ->
MongoDB Atlas Vector Search -> grounded answer with citations."""
import logging
import re
import time
from pathlib import Path

from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel
from pypdf import PdfReader

from . import config, db, llm

log = logging.getLogger("rag")
INDEX = "chunk_vector_index"
CHUNK_WORDS, OVERLAP_SENTENCES = 180, 2
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•▪(\"“])")


# ---------- preprocessing ----------
def clean_pdf_page(text: str) -> tuple[str, str | None]:
    """Remove running headers, page numbers, table-of-contents leaders; fix hyphenation."""
    section, keep = None, []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("Citation: Journal of Shelter Medicine"):
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if nxt and not nxt.startswith("ASV Guidelines"):  # chapter name follows header on odd pages
                section = re.sub(r"^\d+\.\s*", "", nxt)
            continue
        if (not s or re.fullmatch(r"[ivxlc\d]+", s) or ". . . ." in s or s == section
                or s.startswith("ASV Guidelines for Standards of Care")):
            continue
        keep.append(s)
    body = "\n".join(keep)
    body = re.sub(r"(\w)-\n(\w)", r"\1\2", body)  # de-hyphenate "lac-\ntating"
    body = re.sub(r"\s*\n\s*", " ", body)
    return re.sub(r"\s{2,}", " ", body).strip(), section


def load_documents(folder: str) -> list[dict]:
    """Return a list of {source, page, section, text} units."""
    units = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix == ".pdf":
            section = None
            for n, page in enumerate(PdfReader(path).pages, 1):
                text, sec = clean_pdf_page(page.extract_text() or "")
                section = sec or section
                if len(text.split()) > 30:
                    units.append({"source": path.name, "page": n, "section": section, "text": text})
        elif path.suffix in {".md", ".txt"}:
            lines = path.read_text().splitlines()
            url = lines[0].removeprefix("Source: ").strip() if lines and lines[0].startswith("Source:") else None
            # drop site navigation boilerplate (short menu lines)
            text = " ".join(l for l in lines[1:] if len(l.split()) > 3 or l.endswith(":"))
            units.append({"source": path.name, "page": None, "section": url, "text": text})
    return units


def chunk(units: list[dict]) -> list[dict]:
    """Sentence-aware chunks of ~CHUNK_WORDS words with a 2-sentence overlap."""
    out = []
    for u in units:
        sents, buf = _SENT.split(u["text"]), []
        for s in sents:
            buf.append(s)
            if sum(len(x.split()) for x in buf) >= CHUNK_WORDS:
                out.append({**u, "text": " ".join(buf)})
                buf = buf[-OVERLAP_SENTENCES:]
        if buf and (not out or out[-1]["source"] != u["source"] or len(" ".join(buf).split()) > 40):
            out.append({**u, "text": " ".join(buf)})
    return out


# ---------- vector store ----------
def ensure_index():
    names = [i["name"] for i in db.chunks.list_search_indexes()]
    if INDEX not in names:
        db.chunks.create_search_index(SearchIndexModel(name=INDEX, type="vectorSearch", definition={"fields": [
            {"type": "vector", "path": "embedding", "numDimensions": config.EMBED_DIM, "similarity": "cosine"},
            {"type": "filter", "path": "source"}]}))
    for _ in range(120):  # wait until the index is queryable
        idx = next((i for i in db.chunks.list_search_indexes() if i["name"] == INDEX), {})
        if idx.get("queryable"):
            return
        time.sleep(1)
    raise RuntimeError("vector index not ready")


def ingest(force: bool = False) -> int:
    if force:
        db.chunks.delete_many({})
    if db.chunks.estimated_document_count() == 0:
        pieces = chunk(load_documents(config.KNOWLEDGE_DIR))
        vectors = llm.embed([f"{p['section'] or ''}\n{p['text']}" for p in pieces])
        db.chunks.insert_many([{**p, "embedding": v} for p, v in zip(pieces, vectors)])
        log.info("ingested %d chunks", len(pieces))
    ensure_index()
    return db.chunks.count_documents({})


# ---------- retrieval + generation ----------
def retrieve(query: str, k: int = 5) -> list[dict]:
    qv = llm.embed([query], task="RETRIEVAL_QUERY")[0]
    try:
        hits = db.chunks.aggregate([
            {"$vectorSearch": {"index": INDEX, "path": "embedding", "queryVector": qv,
                               "numCandidates": 150, "limit": k}},
            {"$project": {"_id": 0, "embedding": 0, "score": {"$meta": "vectorSearchScore"}}}])
        return list(hits)
    except OperationFailure as e:
        raise RuntimeError(f"vector search unavailable: {e}") from e


def cite(h: dict) -> str:
    return f"{h['source']}" + (f", p.{h['page']}" if h.get("page") else "")


def format_passages(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] ({cite(h)}; section: {h.get('section') or '-'})\n{h['text']}"
                       for i, h in enumerate(hits, 1))


PROMPT = """You answer questions for animal shelter staff using ONLY the numbered passages below.
Cite every claim with the passage number in square brackets, e.g. [2]. If the passages answer the
question only partly, give what they do say. Only if none of the passages is relevant, say
"The knowledge base does not cover this." Do not invent facts that are not in the passages.

Passages:
{passages}

Question: {question}
Answer (concise, cited):"""


def answer(question: str, k: int = 5) -> dict:
    hits = retrieve(question, k)
    msg = llm.chat_model().invoke(PROMPT.format(passages=format_passages(hits), question=question))
    text = msg.text if isinstance(msg.text, str) else msg.text()
    used = sorted({int(n) for grp in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", grp)
                   if 0 < int(n) <= len(hits)})
    return {"answer": text,
            "sources": [{"ref": i, "citation": cite(h), "section": h.get("section"), "score": round(h["score"], 4),
                         "cited": i in used, "excerpt": h["text"][:300], "text": h["text"]} for i, h in enumerate(hits, 1)]}
