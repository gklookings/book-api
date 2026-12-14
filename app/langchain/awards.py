import json
import os
import threading
import uuid
from functools import lru_cache
from typing import Dict, List, Tuple

import requests
from dotenv import load_dotenv
from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from fastapi import UploadFile
from langchain.chat_models import init_chat_model
from langchain.docstore.document import Document
from langchain.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.langchain import shared_models
from langchain_postgres import PGVector

from app.langchain.components import awards_parser
from app.langchain.components.file_extractor import extract_text_from_file

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

COLLECTION_NAME = "awards"
DB_HOST = "ai-books-instance-1.cncnbuvqyldu.eu-central-1.rds.amazonaws.com"

# Below this many entries every entry goes to the LLM (238 entries ≈ 11k
# tokens); above it, only entries for the years asked about plus the closest
# matches.
MAX_FULL_CONTEXT_ENTRIES = 600
SIMILAR_K = 20
# Entries returned to the caller as "context" (citations).
CONTEXT_K = 10

# Chat memory (app.memory) for callers that send a Sessiontoken: the last 10
# questions with their answers verbatim, older ones folded into a summary.
MEMORY_DOMAIN = "awards"
MEMORY_MAX_MESSAGES = 20

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)


@lru_cache(maxsize=1)
def get_llm():
    return init_chat_model("gpt-4o", model_provider="openai", temperature=0)


@lru_cache(maxsize=1)
def get_embeddings():
    return shared_models.hf_embeddings("intfloat/multilingual-e5-small")  # one copy per process


@lru_cache(maxsize=1)
def get_vector_store() -> PGVector:
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=COLLECTION_NAME,
        connection=f"postgresql+psycopg2://{user}:{password}@{DB_HOST}/books",
    )


def load_stored_documents(store: PGVector) -> List[Document]:
    """Every document in the collection, in insertion order."""
    with store.session_maker() as session:
        collection = store.get_collection(session)
        if collection is None:
            return []
        rows = (
            session.query(store.EmbeddingStore.document, store.EmbeddingStore.cmetadata)
            .filter(store.EmbeddingStore.collection_id == collection.uuid)
            .all()
        )
    return [Document(page_content=doc or "", metadata=meta or {}) for doc, meta in rows]


def load_entries(store: PGVector) -> List[Dict]:
    entries = [
        awards_parser.entry_from_metadata(d.metadata) for d in load_stored_documents(store)
    ]
    entries = [e for e in entries if e]
    return sorted(entries, key=lambda e: (e["year"], e["status"] != "winner", e["category"]))


def replace_collection(store: PGVector, documents: List[Document]) -> None:
    """
    Swap the collection's contents for `documents`. Embeddings are computed
    before anything is deleted, so a failure there leaves the old data intact.
    """
    texts = [d.page_content for d in documents]
    vectors = store.embeddings.embed_documents(texts)
    store.delete_collection()
    store.create_collection()
    store.add_embeddings(
        texts=texts, embeddings=vectors, metadatas=[d.metadata for d in documents]
    )


AWARDS_API_URL = "https://adminapi.electronicvillage.org/ad_json_ibAwards_list.php"
AWARDS_API_TIMEOUT = 30  # seconds per page
AWARDS_API_MAX_PAGES = 200  # safety stop if the API never reports its last page

# One sync at a time per process: two syncs of the same year would race on
# delete + insert.
_sync_lock = threading.Lock()


class AwardsSyncError(Exception):
    """A sync that could not run; `status_code` is the HTTP status to answer with."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _fetch_awards_page(year: int, page: int, session_token: str) -> Dict:
    try:
        response = requests.get(
            AWARDS_API_URL,
            params={"year": year, "page": page},
            headers={"sessiontoken": session_token},
            timeout=AWARDS_API_TIMEOUT,
        )
    except requests.RequestException as e:
        raise AwardsSyncError(f"Awards API unreachable (page {page}): {e}", 502)
    if response.status_code != 200:
        raise AwardsSyncError(
            f"Awards API returned HTTP {response.status_code} (page {page})", 502
        )
    try:
        # The body starts with a byte-order mark and a space.
        data = json.loads(response.content.decode("utf-8-sig").strip())
    except ValueError:
        raise AwardsSyncError(f"Awards API returned invalid JSON (page {page})", 502)
    if str(data.get("status")).lower() != "true" or data.get("statusCode") not in (200, "200"):
        raise AwardsSyncError(
            f"Awards API error (page {page}): {data.get('errormessage') or data.get('status')}",
            502,
        )
    return data


def fetch_awards_year(year: int, session_token: str) -> Dict:
    """
    Every record the admin API lists for `year`, following `page` until the
    API reports its last page (or a page brings nothing new).
    """
    records, seen = [], set()
    total, page = None, 0
    while page < AWARDS_API_MAX_PAGES:
        page += 1
        data = _fetch_awards_page(year, page, session_token)
        total = data.get("total", total)
        entities = data.get("entities") or []
        new = [e for e in entities if (e.get("awardId"), e.get("bookId")) not in seen]
        seen.update((e.get("awardId"), e.get("bookId")) for e in new)
        records += new
        if data.get("isLastPage") is True or not new:
            break
        if isinstance(total, int) and len(records) >= total:
            break
    return {"records": records, "pages": page, "total": total}


def replace_year_entries(store: PGVector, year: int, documents: List[Document]) -> int:
    """
    Replace every award entry of `year` with `documents` in one transaction;
    other years and other text are untouched. Returns how many were removed.
    """
    texts = [d.page_content for d in documents]
    vectors = store.embeddings.embed_documents(texts)
    Store = store.EmbeddingStore

    with store.session_maker() as session:
        collection = store.get_collection(session)
        if collection is None:
            store.create_collection()
            collection = store.get_collection(session)
        rows = (
            session.query(Store.id, Store.cmetadata)
            .filter(Store.collection_id == collection.uuid)
            .all()
        )
        old_ids = [
            row_id
            for row_id, meta in rows
            if (meta or {}).get("type") == awards_parser.ENTRY_TYPE
            and (meta or {}).get("year") == year
        ]
        if old_ids:
            session.execute(delete(Store).where(Store.id.in_(old_ids)))
        if documents:
            session.execute(
                insert(Store).values(
                    [
                        {
                            "id": str(uuid.uuid4()),
                            "collection_id": collection.uuid,
                            "embedding": vector,
                            "document": text,
                            "cmetadata": doc.metadata,
                        }
                        for doc, text, vector in zip(documents, texts, vectors)
                    ]
                )
            )
        session.commit()
    return len(old_ids)


def sync_awards_year(year: int, session_token: str) -> Dict:
    """
    Replace the collection's entries for `year` with what the admin API lists
    for it. Raises AwardsSyncError when nothing should change: the API failed,
    or it listed no published records (which is also what an invalid session
    token gets), so a bad token never wipes a year.
    """
    if not _sync_lock.acquire(timeout=1):
        raise AwardsSyncError("Another awards sync is running; try again shortly.", 409)
    try:
        fetched = fetch_awards_year(year, session_token)
        records = fetched["records"]
        published = [r for r in records if r.get("isPublished") is not False]
        entries = [awards_parser.entity_to_entry(r) for r in published]
        entries = [e for e in entries if e and e["year"] == year]
        if not entries:
            raise AwardsSyncError(
                f"The awards API listed no published records for {year}. Check the "
                f"year and the session token (an invalid token also returns no "
                f"records). Existing entries were left unchanged.",
                404,
            )

        documents = [awards_parser.entry_to_document(e) for e in entries]
        removed = replace_year_entries(get_vector_store(), year, documents)
        winners = sum(e["status"] == "winner" for e in entries)
        return {
            "year": year,
            "pages_fetched": fetched["pages"],
            "total_reported": fetched["total"],
            "fetched": len(records),
            "skipped_unpublished": len(records) - len(published),
            "skipped_invalid": len(published) - len(entries),
            "stored": len(entries),
            "winners": winners,
            "nominees": len(entries) - winners,
            "replaced": removed,
        }
    finally:
        _sync_lock.release()


def store_awards_file(file: UploadFile):
    try:
        print(f"Received file: {file}")
        pages = extract_text_from_file(file)
        if not pages:
            return {"error": "No text extracted from the file."}, 400

        pages = sorted(pages, key=lambda d: d.metadata.get("page", 0))
        documents = awards_parser.build_documents(
            [p.page_content for p in pages], text_splitter
        )
        if not documents:
            return {"error": "No text extracted from the file."}, 400

        entries = sum(d.metadata.get("type") == awards_parser.ENTRY_TYPE for d in documents)
        print(f"Storing {len(documents)} documents ({entries} award entries).")
        replace_collection(get_vector_store(), documents)

        return {"status": "success", "entries": entries, "documents": len(documents)}, 200

    except Exception as e:
        return {"error": str(e)}, 500


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You answer questions about literary awards using only the data below.

Rules:
- For any count or total, quote the numbers in SUMMARY exactly. Never count the entries yourself.
- A "winner" is an entry with status Winner. Nominees were nominated and did not win; never count them as winners.
- When a question asks about a year after the latest year in the data, say there is no data for that year yet and name the latest year available.
- Answer in the language of the question. Keep book titles as written in the data.
- If the data does not contain the answer, say you do not have that information.
- Use CONVERSATION HISTORY only to understand what a follow-up question refers to ("that year", "his other books", "and the nominees?"). Take every fact from the data, never from earlier answers.
- A question that names no year but means one ("that year", "the same year", "how many winners?" in a follow-up) is about YEAR IN FOCUS.
- For an author's entries, or authors who appear more than once or in several years, use AUTHOR INDEX: it is complete, so check every author asked about against it.
- Be concise. Write for the reader: never mention the sections below (SUMMARY, ENTRIES, YEAR IN FOCUS, AUTHOR INDEX, CONVERSATION HISTORY) by name. When a question needs a year and none is known, ask which year they mean.

CONVERSATION HISTORY:
{history}

YEAR IN FOCUS: {year_focus}

SUMMARY:
{summary}

ENTRIES (status | year | award | category | book | author):
{entries}

AUTHOR INDEX (authors with more than one entry):
{author_index}

OTHER TEXT FROM THE AWARDS FILE:
{other_text}""",
        ),
        ("human", "{question}"),
    ]
)


def _question_years(question: str, history: str) -> Tuple[set, bool]:
    """
    Years the question asks about, and whether they came from the history: a
    follow-up that names none ("that year", "the same year") keeps the years
    of the latest earlier question that named one.
    """
    years = awards_parser.years_in(question)
    if years or not history:
        return set(years), False
    previous = [line for line in history.splitlines() if line.startswith("User: ")]
    for line in reversed(previous):
        years = awards_parser.years_in(line)
        if years:
            return set(years), True
    return set(), False


def _year_focus(years: set, from_history: bool) -> str:
    if not years:
        return "none"
    listed = ", ".join(map(str, sorted(years)))
    if from_history:
        return f"{listed} (the question names no year; the conversation is about this year)"
    return listed


def _select_entries(years: set, entries: List[Dict], similar: List[Document]) -> List[Dict]:
    if len(entries) <= MAX_FULL_CONTEXT_ENTRIES:
        return entries
    picked = [e for e in entries if e["year"] in years]
    for doc in similar:
        entry = awards_parser.entry_from_metadata(doc.metadata)
        if entry and entry not in picked:
            picked.append(entry)
    return picked


def query_awards(question: str, conversation_history: str = ""):
    """
    Answer a question about the awards. `conversation_history` is the text
    app.memory.service.load_context returns for the caller's session ("" for
    a stateless question).
    """
    try:
        store = get_vector_store()
        entries = load_entries(store)
        similar = store.similarity_search(question, k=SIMILAR_K)
        other_text = [
            d.page_content
            for d in similar
            if d.metadata.get("type") != awards_parser.ENTRY_TYPE
        ]

        years, from_history = _question_years(question, conversation_history)
        selected = _select_entries(years, entries, similar)
        messages = PROMPT.format_messages(
            history=conversation_history or "none",
            year_focus=_year_focus(years, from_history),
            author_index=awards_parser.author_index(entries),
            summary=awards_parser.summarize(entries),
            entries="\n".join(awards_parser.entry_to_text(e) for e in selected) or "none",
            other_text="\n\n".join(other_text[:5]) or "none",
            question=question,
        )
        answer = get_llm().invoke(messages).content

        # Citations: entries for the years asked about, then the closest matches.
        context = [awards_parser.entry_to_document(e) for e in entries if e["year"] in years]
        context += [d for d in similar if d not in context][: max(CONTEXT_K - len(context), 0)]

        return {"question": question, "answer": answer, "context": context}, 200
    except Exception as e:
        return {"error": str(e)}, 500
