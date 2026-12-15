"""
Final text and chunks for the v2 upload (chromadbUploadPlan.md §5.6).

Same format as every other book in `books`:
    "Page Number : N <page text>" for each page with text, joined by spaces,
    cut into windows of 512 tokens of the multilingual mpnet tokenizer, 50 overlapping.

Two changes from the v1 chunker (chroma_store.split_text_into_chunks):
  - windows start and end on whitespace, so no word is cut in half;
  - a chunk that starts part-way through a page begins with that page's marker,
    so every chunk carries its own page (retrieval.assign_pages reads a marker at
    the very start of a chunk as the chunk's page).

Runs in the upload worker process: only the `tokenizers` library is loaded here
(no torch). Its token ids are the same as transformers' AutoTokenizer for this model.
"""

import bisect
import os
import re
import threading

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MAX_TOKENS = 512
OVERLAP = 50
MARKER_RE = re.compile(r"Page Number\s*:\s*(\d+)")

# §5.6 step 4: stop before writing when the text is far bigger than the book.
MAX_TEXT_RATIO = 1.5        # final text vs. the Alwaraq text
MAX_CHUNKS_PER_PAGE = 6

# Characters of text tokenized per call (whole pages; see _token_offsets).
SEGMENT_CHARS = 50_000

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_tokenizer = None
_tokenizer_lock = threading.Lock()


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        with _tokenizer_lock:
            if _tokenizer is None:
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_pretrained(EMBEDDING_MODEL)
                # tokenizer.json ships with a 128-token cut-off for the model's input;
                # chunking needs the whole text.
                tokenizer.no_truncation()
                tokenizer.no_padding()
                _tokenizer = tokenizer
    return _tokenizer


def build_text(pages: dict[int, str]) -> tuple[str, list[tuple[int, int]]]:
    """The book text and (character offset, page) where each page's marker starts."""
    parts, starts, offset = [], [], 0
    for page in sorted(pages):
        body = " ".join((pages[page] or "").split())
        if not body:
            continue
        piece = f"Page Number : {page} {body}"
        if parts:
            offset += 1  # the joining space
        starts.append((offset, page))
        parts.append(piece)
        offset += len(piece)
    return " ".join(parts), starts


def _token_offsets(text: str, page_offsets: list[int], tokenizer) -> tuple["np.ndarray", "np.ndarray"]:
    """(start, end) character offsets of every token, as two int arrays.

    The text is encoded a group of pages at a time (about SEGMENT_CHARS each, cut where a
    page's marker starts, the joining space left out). The tokenizer splits on whitespace,
    so the offsets are exactly those of encoding the whole text at once, but memory stays
    small: encoding book 89 (6,411 pages) in one call peaked at 5.7 GB; in segments, 1.1 GB.
    """
    import numpy as np

    cuts = [0]
    for off in page_offsets[1:]:
        if off - cuts[-1] >= SEGMENT_CHARS:
            cuts.append(off)
    cuts.append(len(text) + 1)
    starts, ends = [], []
    for a, b in zip(cuts, cuts[1:]):
        offsets = tokenizer.encode(text[a:b - 1], add_special_tokens=False).offsets
        if offsets:
            arr = np.asarray(offsets, dtype=np.int64).reshape(-1, 2) + a
            starts.append(arr[:, 0].astype(np.int32))
            ends.append(arr[:, 1].astype(np.int32))
    if not starts:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    return np.concatenate(starts), np.concatenate(ends)


def _word_start(text: str, tok_start, i: int, floor: int) -> int:
    """Move token i back to the first token of the word it belongs to (not before `floor`)."""
    while i > floor and tok_start[i] > 0 and not text[int(tok_start[i]) - 1].isspace():
        i -= 1
    return i


def chunk_pages(pages: dict[int, str], max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP, tokenizer=None) -> list[str]:
    text, starts = build_text(pages)
    if not text:
        return []
    tokenizer = tokenizer or get_tokenizer()
    page_offsets = [o for o, _ in starts]
    tok_start, tok_end = _token_offsets(text, page_offsets, tokenizer)
    n = len(tok_start)

    marker_spans = [(o, o + len(f"Page Number : {p}")) for o, p in starts]

    def inside_marker(pos: int) -> tuple[int, int] | None:
        k = bisect.bisect_right(page_offsets, pos) - 1
        if k >= 0 and marker_spans[k][0] < pos <= marker_spans[k][1]:
            return marker_spans[k]
        return None

    chunks, i = [], 0
    while i < n:
        end = min(i + max_tokens, n)
        s, e = int(tok_start[i]), int(tok_end[end - 1])
        span = inside_marker(s)
        if span:  # never start part-way through "Page Number : N"
            s = span[0]
        if end < n:
            # End on whitespace: drop a word that the window would cut in half.
            cut = text.rfind(" ", s, int(tok_start[end]) + 1)
            if cut > s + (e - s) // 2:
                e = cut
            span = inside_marker(e) or inside_marker(e - 1)
            if span and span[0] > s:  # nor end on a dangling marker
                e = span[0]
            # e <= start of token `end`, so the answer lies in [i, end]: search only there
            # (a searchsorted over the whole array costs a copy of it on every call).
            end = max(bisect.bisect_left(tok_start, e, i, end + 1), i + 1)
        body = text[s:e].strip()
        if body:
            page = starts[bisect.bisect_right(page_offsets, s) - 1][1] if s >= page_offsets[0] else starts[0][1]
            if not body.startswith("Page Number"):
                body = f"Page Number : {page} {body}"
            chunks.append(body)
        if end >= n:
            break
        nxt = _word_start(text, tok_start, max(end - overlap, i + 1), i + 1)
        i = nxt if nxt > i else end
    return chunks


def size_problem(final_chars: int, alwaraq_chars: int, chunks: int, pages: int) -> str | None:
    """A plain-language reason to stop before writing, or None (§5.6 step 4)."""
    if alwaraq_chars and final_chars > MAX_TEXT_RATIO * alwaraq_chars:
        return (f"the text to store ({final_chars:,} characters) is more than {MAX_TEXT_RATIO}× the Alwaraq text "
                f"({alwaraq_chars:,} characters); nothing was written")
    if pages and chunks > MAX_CHUNKS_PER_PAGE * pages:
        return (f"{chunks:,} chunks for {pages:,} pages is more than {MAX_CHUNKS_PER_PAGE} per page; "
                "nothing was written")
    return None


def chunk_pages_covered(chunk: str, page_start: int | None = None) -> set[int]:
    """Pages a stored chunk covers: its first page and every marker inside it."""
    found = {int(m.group(1)) for m in MARKER_RE.finditer(chunk or "")}
    if page_start is not None:
        found.add(page_start)
    return found
