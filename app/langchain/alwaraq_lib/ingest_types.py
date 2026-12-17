"""
Shared types for the v2 book upload (chromadbUploadPlan.md §5).

    ingest_sources  gets the Alwaraq text, the book's PDFs and extra uploaded files  -> AlwaraqText, Source
    ingest_align    same-book check, page alignment, quality score, page merge       -> Alignment, MergeResult
    ingest          runs the steps (chunking, embedding, write, self-check)
    upload_jobs     the jobs table, the background runner and the status

Everything here must stay picklable: `ingest.prepare` runs in a spawned worker
process and hands its result back to the API process.
"""

from dataclasses import dataclass, field

# The job's steps, in order, as shown on the status link (step_no = index + 1).
STEPS = (
    "intake",        # 1 check the book on Alwaraq, read its details
    "alwaraq_text",  # 2 json_bookallpages.php (+ per-page fallback)
    "files",         # 3 download the book's PDFs, read them and any extra uploaded files
    "compare",       # 4 same-book check and page alignment
    "merge",         # 5 cleaner text wins, page by page
    "chunk",         # 6 final text, chunks, size check
    "embed",         # 7 local embedding model
    "write",         # 8 one transaction + book details, profile, card, caches
    "prepare",       # 9 voice-search preparation: windows (local model) + OpenAI pieces (book_prep)
    "check",         # 10 self-check and report
)

# Source.kind
KIND_ALWARAQ_TEXT = "alwaraq_text"
KIND_ALWARAQ_PDF = "alwaraq_pdf"
KIND_UPLOAD = "upload"

# Source.status
STATUS_OK = "ok"
STATUS_SCANNED = "scanned"            # no text layer
STATUS_UNREADABLE = "unreadable"      # could not be opened / parsed
STATUS_DUPLICATE = "duplicate"        # same sha256 as another source (read once)
STATUS_TOO_LARGE = "too_large"
STATUS_DOWNLOAD_FAILED = "download_failed"
STATUS_UNSUPPORTED = "unsupported"    # file type we cannot read

# Alignment.verdict
VERDICT_SAME = "same book"
VERDICT_EXTRA = "book + extra material"
VERDICT_PART = "part of the book"
VERDICT_DIFFERENT = "different book, translation or collection"
VERDICT_UNCLEAR = "unclear"
USED_VERDICTS = (VERDICT_SAME, VERDICT_EXTRA, VERDICT_PART)


class IngestError(Exception):
    """A failure to report to the user as is: the message is plain language, no internals."""


@dataclass
class Source:
    """A PDF or file, already cleaned (§5.2): text per page of the file."""
    name: str                       # "91966-2.pdf" or "upload: notes.docx"
    kind: str                       # KIND_ALWARAQ_PDF | KIND_UPLOAD
    pages: list[str]                # cleaned text per file page; one entry for files without pages
    paginated: bool                 # True for PDFs, False for docx/txt/xlsx
    sha256: str | None = None
    size_bytes: int | None = None
    status: str = STATUS_OK
    note: str | None = None         # plain-language detail for the report

    @property
    def usable(self) -> bool:
        return self.status == STATUS_OK and any(p.strip() for p in self.pages)


@dataclass
class AlwaraqText:
    """W: the Alwaraq reader text, the reference for page numbers (§5.2)."""
    pages: dict[int, str]           # page 1..N -> text ("" for an empty page)
    total_pages: int                # N, from the book list (or the highest marker when larger)
    via: str                        # "allpages", "allpages+perpage", "perpage"
    seconds: float
    fetched_per_page: list[int] = field(default_factory=list)   # pages fetched one by one (fallback)
    pdf_urls: list[str] = field(default_factory=list)           # bookPDFs[].pdfFile from the same reply
    meta: dict = field(default_factory=dict)                    # name, author from the all-pages reply
    warnings: list[str] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return any(t.strip() for t in self.pages.values())


@dataclass
class Alignment:
    """One source aligned to the Alwaraq pages (§5.4)."""
    source_name: str
    words: list[str]                # the source's original words (whitespace split, all pages in order)
    word_page: list[int | None]     # Alwaraq page of each word; None = belongs to no page (left out)
    coverage: float                 # share of W pages with >= 50% of their words covered by in-order windows
    containment: float              # in-order windows / all windows (in-order = longest non-decreasing run only)
    verdict: str                    # one of the VERDICT_* values
    shingle_size: int               # 4, or 3 after the low-hit retry
    hit_rate: float                 # share of source shingles that hit a unique W anchor

    @property
    def used(self) -> bool:
        return self.verdict in USED_VERDICTS

    @property
    def words_left_out(self) -> int:
        return sum(1 for p in self.word_page if p is None) if self.used else len(self.words)


@dataclass
class MergeResult:
    """The final text per Alwaraq page after 'cleaner source wins' (§5.5)."""
    pages: dict[int, str]                       # page -> final text ("" when no source has text)
    choice: dict[int, str]                      # page -> name of the source used ("alwaraq text", "91966-2.pdf", ...)
    quality: dict[str, float]                   # source name -> average quality over the pages it was a candidate for
    gap_filled_pages: list[int] = field(default_factory=list)    # empty W pages filled from a file
    duplicate_pages: list[list[int]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
