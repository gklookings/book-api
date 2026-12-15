"""
v2 book upload, steps 1-3 (chromadbUploadPlan.md §5.1-5.2): the Alwaraq text (W), the book's
PDFs and any extra uploaded files (P), read and cleaned.

Runs inside a spawned worker process, so the imports stay light: stdlib, requests, and pypdf /
docx2txt only when a file of that type is read. No model, database or server imports.
"""

import hashlib
import html
import json
import os
import re
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote, urlparse
from xml.etree import ElementTree

import requests

from app.langchain.alwaraq_lib.ingest_types import (
    KIND_ALWARAQ_PDF,
    STATUS_DOWNLOAD_FAILED,
    STATUS_DUPLICATE,
    STATUS_OK,
    STATUS_SCANNED,
    STATUS_TOO_LARGE,
    STATUS_UNREADABLE,
    STATUS_UNSUPPORTED,
    AlwaraqText,
    IngestError,
    Source,
)

ALWARAQ_API = "https://alwaraqapi.electronicvillage.org"
MAX_FILE_BYTES = 300 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 300)          # connect, read (seconds)
ALLOWED_UPLOAD_EXTENSIONS = (".pdf", ".docx", ".txt", ".xlsx")

SMALL_TIMEOUT = (10, 60)              # book list and single pages
ALLPAGES_RETRY_WAITS = (5, 30)        # two retries of the all-pages call
PAGE_THREADS = 10
CHUNK_BYTES = 1024 * 1024

_sleep = time.sleep                   # patched in tests

_PAGE_MARKER = re.compile(r"Page Number\s*:\s*(\d+)")
_SPACES = re.compile(r"\s+")
_NO_RECORDS = "No records Fetched"


def _report(progress, percent: int, detail: str) -> None:
    if progress is None:
        return
    try:
        progress(int(percent), detail)
    except Exception:  # a broken progress callback must not stop the job
        pass


def _collapse(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def _decode(content: bytes) -> str:
    return content.decode("utf-8", "replace")


# ── Step 1: the book list ────────────────────────────────────────────────────


def book_entity(book_id: str, language: int) -> dict:
    """The book's entry in json_booklist.php (language 1 = Arabic, 2 = English)."""
    url = f"{ALWARAQ_API}/json_booklist.php?bookId={book_id}&language={language}"
    data = None
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=SMALL_TIMEOUT)
            if resp.status_code == 200:
                data = json.loads(_decode(resp.content), strict=False)
                break
        except (requests.RequestException, ValueError):
            pass
        if attempt < 2:
            _sleep(2 * (attempt + 1))
    if data is None:
        raise IngestError("Alwaraq could not be reached; try again later")
    entities = data.get("entities") if isinstance(data, dict) else None
    found = entities[0] if isinstance(entities, list) and entities and isinstance(entities[0], dict) else {}
    if str(found.get("bookId", "")).strip() != str(book_id).strip():
        raise IngestError(f"Book {book_id} is not on Alwaraq")
    return found


# ── Step 2: the Alwaraq text ─────────────────────────────────────────────────


def parse_full_book_pages(full: str) -> tuple[dict[int, str], str]:
    """Split `fullBookPages` on its `Page Number : N` markers -> ({page: text}, text before the first marker)."""
    parts = _PAGE_MARKER.split(full or "")
    before = _collapse(html.unescape(parts[0]))
    pages: dict[int, str] = {}
    for i in range(1, len(parts) - 1, 2):
        n = int(parts[i])
        text = _collapse(html.unescape(parts[i + 1]))
        if n in pages:
            pages[n] = f"{pages[n]} {text}".strip()
        else:
            pages[n] = text
    return pages, before


def _fetch_allpages(book_id: str) -> tuple[dict | None, str]:
    """The all-pages reply as a dict, or (None, reason) after three tries."""
    url = f"{ALWARAQ_API}/json_bookallpages.php?language=2&bookId={book_id}"
    reason = ""
    waits = (0,) + ALLPAGES_RETRY_WAITS
    for attempt, wait in enumerate(waits):
        if wait:
            _sleep(wait)
        try:
            resp = requests.get(url, timeout=DOWNLOAD_TIMEOUT)
            if resp.status_code != 200:
                reason = f"HTTP {resp.status_code}"
                continue
            try:
                data = json.loads(_decode(resp.content), strict=False)
            except ValueError:
                reason = "the reply was not JSON (server error page)"
                continue
            if not isinstance(data, dict):
                reason = "the reply was not a JSON object"
                continue
            if not data.get("status"):
                reason = f"status false ({data.get('errormessage') or 'no message'})"
                continue
            return data, ""
        except requests.RequestException as exc:
            reason = f"network error ({type(exc).__name__})"
    return None, reason


def _fetch_page(book_id: str, page: int) -> str | None:
    """Text of one page from json_bookpage.php; "" for an empty page, None when it could not be fetched."""
    url = f"{ALWARAQ_API}/json_bookpage.php?bookId={book_id}&page={page}&language=2"
    try:
        resp = requests.get(url, timeout=SMALL_TIMEOUT)
    except requests.RequestException:
        return None
    if resp.status_code != 200:
        return None
    raw = _decode(resp.content)
    if _NO_RECORDS in raw:  # an empty page; that reply is not valid JSON
        return ""
    try:
        data = json.loads(raw, strict=False)  # some pages hold raw control characters
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return _collapse(html.unescape(data.get("pageStriped") or ""))


def _fetch_pages(book_id: str, numbers: list[int], progress=None) -> tuple[dict[int, str], list[int]]:
    """Fetch pages one by one (10 threads, one retry per failed page) -> (texts, still failing)."""
    got: dict[int, str] = {}
    todo = list(numbers)
    for round_no in range(2):
        if not todo:
            break
        failed = []
        step = max(1, len(todo) // 4)
        with ThreadPoolExecutor(PAGE_THREADS) as pool:
            for done, (n, text) in enumerate(zip(todo, pool.map(lambda p: _fetch_page(book_id, p), todo)), 1):
                if text is None:
                    failed.append(n)
                else:
                    got[n] = text
                if round_no == 0 and done % step == 0 and done < len(todo):
                    _report(progress, 50 + 45 * done // len(todo), f"fetched {done} of {len(todo)} pages one by one")
        todo = failed
    return got, todo


def fetch_alwaraq_text(book_id: str, total_pages: int, progress=None) -> AlwaraqText:
    """W: the whole book in one json_bookallpages.php call; missing pages fetched one by one."""
    started = time.monotonic()
    warnings: list[str] = []
    _report(progress, 5, "asking Alwaraq for all pages")
    data, reason = _fetch_allpages(book_id)

    pages: dict[int, str] = {}
    pdf_urls: list[str] = []
    meta: dict = {}
    if data is not None:
        pages, before = parse_full_book_pages(data.get("fullBookPages") or "")
        if 0 in pages:  # a "Page Number : 0" marker: keep its text with page 1
            before = f"{before} {pages.pop(0)}".strip()
        if before:
            pages[1] = f"{before} {pages.get(1, '')}".strip()
            warnings.append("Some text came before the first page marker; it was added to page 1.")
        for item in data.get("bookPDFs") or []:
            url = (item.get("pdfFile") or "").strip() if isinstance(item, dict) else ""
            if url and url not in pdf_urls:
                pdf_urls.append(url)
        for key in ("name", "author"):
            value = data.get(key)
            meta[key] = _collapse(html.unescape(value)) if isinstance(value, str) else value
    else:
        warnings.append(f"The Alwaraq all-pages call failed 3 times ({reason}); every page was fetched one by one.")

    n = max(int(total_pages or 0), 0)
    highest = max(pages) if pages else 0
    if highest > n:
        warnings.append(
            f"The Alwaraq text has pages up to {highest} but the book list says {n} pages; using {highest}."
        )
        n = highest

    missing = [p for p in range(1, n + 1) if p not in pages]
    fetched: list[int] = []
    if missing:
        if data is not None:
            shown = ", ".join(map(str, missing[:10])) + (f" and {len(missing) - 10} more" if len(missing) > 10 else "")
            warnings.append(
                f"{len(missing)} page(s) were missing from the all-pages reply and were fetched one by one: {shown}."
            )
        _report(progress, 50, f"fetching {len(missing)} page(s) one by one")
        got, failed = _fetch_pages(book_id, missing, progress)
        if failed:
            shown = ", ".join(map(str, failed[:10])) + (f" and {len(failed) - 10} more" if len(failed) > 10 else "")
            raise IngestError(f"Alwaraq did not return pages {shown}; try again later")
        pages.update(got)
        fetched = sorted(got)

    via = "perpage" if data is None else ("allpages+perpage" if fetched else "allpages")
    _report(progress, 100, f"Alwaraq text: {n} pages")
    return AlwaraqText(
        pages={p: pages.get(p, "") for p in range(1, n + 1)},
        total_pages=n,
        via=via,
        seconds=round(time.monotonic() - started, 2),
        fetched_per_page=fetched,
        pdf_urls=pdf_urls,
        meta=meta,
        warnings=warnings,
    )


# ── Step 3: files ────────────────────────────────────────────────────────────


def _url_basename(url: str) -> str:
    return os.path.basename(unquote(urlparse(url).path)) or "download"


def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(name)).strip("._") or "download"
    return name[:150]


def download_file(url: str, folder: str) -> tuple[str | None, str, str | None]:
    """Stream `url` into `folder` -> (path, status, note). Never raises for a bad download."""
    os.makedirs(folder, exist_ok=True)
    name = _safe_name(_url_basename(url))
    path = os.path.join(folder, name)
    stem, ext = os.path.splitext(name)
    k = 1
    while os.path.exists(path):  # two URLs with the same file name
        k += 1
        path = os.path.join(folder, f"{stem}_{k}{ext}")
    limit_mb = MAX_FILE_BYTES // (1024 * 1024)
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as resp:
            if resp.status_code != 200:
                return None, STATUS_DOWNLOAD_FAILED, f"HTTP {resp.status_code}"
            length = (resp.headers or {}).get("Content-Length")
            if length and str(length).isdigit() and int(length) > MAX_FILE_BYTES:
                return None, STATUS_TOO_LARGE, f"larger than {limit_mb} MB"
            size = 0
            with open(path, "wb") as fh:
                for chunk in resp.iter_content(CHUNK_BYTES):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        break
                    fh.write(chunk)
            if size > MAX_FILE_BYTES:
                _remove(path)
                return None, STATUS_TOO_LARGE, f"larger than {limit_mb} MB"
    except (requests.RequestException, OSError) as exc:
        _remove(path)
        return None, STATUS_DOWNLOAD_FAILED, f"download failed ({type(exc).__name__})"
    return path, STATUS_OK, None


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


_LETTER = r"[^\W\d_]"
_HYPHEN_BREAK = re.compile(rf"(?<={_LETTER})( ?)-[ \t]*\r?\n[ \t]*(?=({_LETTER}))")
_DIGITS = re.compile(r"\d+")


def _join_hyphen(m: re.Match) -> str:
    # "ob-\nserve" -> "observe". "ex -\ncessively" (a space before the hyphen, as some PDFs
    # print it) only when the next word starts in lower case, so a dash before a name stays.
    if m.group(1) and not m.group(2).islower():
        return m.group(0)
    return ""


def _strip_controls(text: str) -> str:
    return "".join(" " if unicodedata.category(c) == "Cc" and not c.isspace() else c for c in text)


def _header_key(line: str) -> str:
    """A line's form for header/footer counting: lower case, no digits, no control characters."""
    key = _DIGITS.sub("", line.lower())
    return _collapse(_strip_controls(key))


# A control character standing next to a space or line break, e.g. the page-number glyph in
# "Andersen's Fairy Tales \x18only be pleased": older pypdf (4.x, the server's) puts no line
# break after a running header, only this glyph, so the header shares a line with the text.
_CTRL = r"\x00-\x08\x0b\x0c\x0e-\x1b\x7f"  # control characters that are not whitespace
_CONTROL_BREAK = re.compile(rf"[ \t\r\n]*[{_CTRL}]+[ \t\r\n]*")


def _control_as_line_break(text: str) -> str:
    """A control character beside whitespace ends a line (one inside a word is left alone)."""
    return _CONTROL_BREAK.sub(lambda m: "\n" if m.group() != m.group().strip(" \t\r\n") else m.group(), text)


def _remove_running_lines(pages: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    split = [_control_as_line_break(p).splitlines() for p in pages]
    for lines in split:
        for key in {_header_key(ln) for ln in lines if len(ln.split()) <= 8}:
            counts[key] = counts.get(key, 0) + 1
    limit = 0.3 * len(pages)

    # A header that older pypdf runs into the page's first line ("Andersen's Fairy Tales 10'Ah, if
    # it were ..."): a phrase of 2+ words that stands as a line of its own on at least 3 pages and
    # starts the first line (or ends the last line) of enough other pages to make it a running line.
    candidates = [k for k, c in counts.items() if c >= 3 and len(k.split()) >= 2]
    glued: dict[str, re.Pattern] = {}
    for key in candidates:
        words = [re.escape(w) for w in key.split()]
        body = r"\s+".join(words)
        head = re.compile(r"^\s*" + body + rf"[\s\d{_CTRL}]*", re.IGNORECASE)
        foot = re.compile(rf"[\s\d{_CTRL}]*" + body + r"\s*$", re.IGNORECASE)
        edge = sum(1 for lines in split if _edge_match(lines, head, foot))
        if counts[key] + edge > limit:
            glued[key] = (head, foot)
    running = {k for k, c in counts.items() if c > limit} | set(glued)
    if not running:
        return pages

    out = []
    for lines in split:
        kept = [ln for ln in lines if not (len(ln.split()) <= 8 and _header_key(ln) in running)]
        for head, foot in glued.values():
            _strip_edges(kept, head, foot)
        out.append(kept)
    _strip_leading_page_numbers(out, limit)
    return ["\n".join(kept) for kept in out]


# 1-4 digits, some of them possibly drawn as glyphs ("\x181II." is page 21 then "II.").
_LEADING_NUMBER = re.compile(rf"^\s*[{_CTRL}]*(?:\d[{_CTRL}]*){{1,4}}(?!\d)[ \t]*")


def _strip_leading_page_numbers(pages: list[list[str]], limit: float) -> None:
    """Page-number remnants at the top of a page ("11care of the pigs", "1 THE SHOES ...", older pypdf).
    Only when more than `limit` pages start with a number: real text rarely does that."""
    firsts = [_edge_lines(lines)[0] for lines in pages]
    starting = [i for i, f in enumerate(firsts) if f is not None and _LEADING_NUMBER.match(pages[i][f])]
    if len(starting) <= limit:
        return
    for i in starting:
        f = firsts[i]
        pages[i][f] = _LEADING_NUMBER.sub("", pages[i][f], count=1)


def _edge_lines(lines: list[str]) -> tuple[int | None, int | None]:
    filled = [i for i, ln in enumerate(lines) if ln.strip()]
    return (filled[0], filled[-1]) if filled else (None, None)


def _edge_match(lines: list[str], head: re.Pattern, foot: re.Pattern) -> bool:
    first, last = _edge_lines(lines)
    if first is None:
        return False
    return bool(head.match(lines[first]) and head.sub("", lines[first]).strip()) or \
        bool(foot.search(lines[last]) and foot.sub("", lines[last]).strip())


def _strip_edges(lines: list[str], head: re.Pattern, foot: re.Pattern) -> None:
    """Remove a glued running header from the first line and a glued footer from the last (in place)."""
    first, last = _edge_lines(lines)
    if first is None:
        return
    lines[first] = head.sub("", lines[first], count=1)
    first, last = _edge_lines(lines)
    if last is not None:
        lines[last] = foot.sub("", lines[last], count=1)


def clean_pages(pages: list[str], paginated: bool) -> list[str]:
    """§5.2 clean-up: running headers/footers (paginated, >= 5 pages), line-end hyphens, whitespace,
    split first letters."""
    pages = [p or "" for p in pages]
    # Headers go first, so a footer under a hyphenated last line is not glued to it.
    if paginated and len(pages) >= 5:
        pages = _remove_running_lines(pages)
    out = []
    for text in pages:
        text = _HYPHEN_BREAK.sub(_join_hyphen, text)
        out.append(_collapse(_strip_controls(text)))
    return _join_split_capitals(out)


# A large first letter read as a word of its own: "M any years ago", "T here was once" (pypdf 6
# on 91966-2.pdf, at the start of each story). Not A or I: "A new" and "I am" are real words.
_SPLIT_CAPITAL = re.compile(r"(?<![\w’'\-])([B-HJ-Z]) ([a-z]+)\b")
_LATIN_WORD = re.compile(r"[A-Za-z]+")


def _join_split_capitals(pages: list[str]) -> list[str]:
    """Join a lone capital to the word part after it, only when the joined word occurs
    elsewhere in the same file ("Many" for "M any"), so real one-letter words stay."""
    if not any(_SPLIT_CAPITAL.search(p) for p in pages):
        return pages
    vocab = {w.lower() for p in pages for w in _LATIN_WORD.findall(p)}

    def join(m: re.Match) -> str:
        word = m.group(1) + m.group(2)
        return word if word.lower() in vocab else m.group(0)

    return [_SPLIT_CAPITAL.sub(join, p) for p in pages]


def _sha256_and_size(path: str) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_BYTES), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _read_pdf(path: str) -> tuple[list[str], int]:
    import pypdf

    reader = pypdf.PdfReader(path)
    pages, failed = [], 0
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
            failed += 1
    return pages, failed


def _read_docx(path: str) -> str:
    import docx2txt

    return docx2txt.process(path) or ""


def _read_txt(path: str) -> str:
    with open(path, "rb") as fh:
        raw = fh.read()
    for encoding in ("utf-8-sig", "cp1256"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_NS_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _xlsx_text(elem) -> str:
    """Text of a shared/inline string: all <t> pieces, without phonetic runs."""
    parts = []
    for child in elem:
        if child.tag == f"{_NS_MAIN}t":
            parts.append(child.text or "")
        elif child.tag == f"{_NS_MAIN}r":
            parts.extend(t.text or "" for t in child.iter(f"{_NS_MAIN}t"))
    return "".join(parts)


def _xlsx_sheet_paths(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    try:
        rels = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels.iter(f"{_NS_PKG_REL}Relationship")}
        book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        paths = []
        for sheet in book.iter(f"{_NS_MAIN}sheet"):
            target = targets.get(sheet.get(f"{_NS_REL}id")) or ""
            path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            if path in names:
                paths.append(path)
        if paths:
            return paths
    except (KeyError, ElementTree.ParseError):
        pass
    found = [n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)]
    return sorted(found, key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))


def _read_xlsx(path: str) -> str:
    rows_out = []
    with zipfile.ZipFile(path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [_xlsx_text(si) for si in root.iter(f"{_NS_MAIN}si")]
        for sheet_path in _xlsx_sheet_paths(zf):
            root = ElementTree.fromstring(zf.read(sheet_path))
            for row in root.iter(f"{_NS_MAIN}row"):
                cells = []
                for c in row.iter(f"{_NS_MAIN}c"):
                    kind = c.get("t")
                    v = c.find(f"{_NS_MAIN}v")
                    if kind == "inlineStr":
                        is_ = c.find(f"{_NS_MAIN}is")
                        value = _xlsx_text(is_) if is_ is not None else ""
                    elif v is None or v.text is None:
                        value = ""
                    elif kind == "s":
                        try:
                            value = shared[int(v.text)]
                        except (ValueError, IndexError):
                            value = ""
                    else:
                        value = v.text
                    if value.strip():
                        cells.append(value.strip())
                if cells:
                    rows_out.append(" ".join(cells))
    return "\n".join(rows_out)


def read_file(path: str, display_name: str, kind: str) -> Source:
    """Read one PDF/docx/txt/xlsx into a cleaned Source. Never raises: a bad file gets a status."""
    src = Source(name=display_name, kind=kind, pages=[], paginated=False)
    try:
        src.sha256, src.size_bytes = _sha256_and_size(path)
    except OSError:
        src.status, src.note = STATUS_UNREADABLE, "the file could not be opened"
        return src
    ext = os.path.splitext(path)[1].lower() or os.path.splitext(display_name)[1].lower()
    try:
        if ext == ".pdf":
            raw, failed = _read_pdf(path)
            src.paginated = True
            if not raw:
                src.status, src.note = STATUS_UNREADABLE, "the PDF has no pages"
                return src
            if failed == len(raw):
                src.status, src.note = STATUS_UNREADABLE, "no page of the PDF could be read"
                return src
            if failed:
                src.note = f"{failed} of {len(raw)} pages could not be read"
        elif ext == ".docx":
            raw = [_read_docx(path)]
        elif ext == ".txt":
            raw = [_read_txt(path)]
        elif ext == ".xlsx":
            raw = [_read_xlsx(path)]
        else:
            src.status, src.note = STATUS_UNSUPPORTED, f"file type {ext or 'unknown'} is not supported"
            return src
    except Exception as exc:
        src.status = STATUS_UNREADABLE
        src.note = f"could not be read ({type(exc).__name__})"
        return src

    src.pages = clean_pages(raw, src.paginated)
    if src.paginated:
        thin = sum(1 for p in src.pages if len(p) < 20)
        if thin > 0.8 * len(src.pages):
            src.status, src.note = STATUS_SCANNED, "no text layer (scanned images)"
    return src


def fetch_alwaraq_pdfs(urls: list[str], folder: str, progress=None) -> list[Source]:
    """Download and read each of the book's PDFs, in order."""
    sources = []
    for i, url in enumerate(urls):
        name = _url_basename(url)
        _report(progress, 100 * i // max(len(urls), 1), f"downloading {name}")
        path, status, note = download_file(url, folder)
        if status != STATUS_OK or path is None:
            sources.append(Source(name=name, kind=KIND_ALWARAQ_PDF, pages=[], paginated=True, status=status, note=note))
            continue
        sources.append(read_file(path, name, KIND_ALWARAQ_PDF))
    _report(progress, 100, f"{len(urls)} PDF(s) read")
    return sources


def dedupe_sources(sources: list[Source]) -> list[Source]:
    """Mark a source whose sha256 equals an earlier one's as a duplicate (in place; order kept)."""
    first: dict[str, Source] = {}
    for src in sources:
        if not src.sha256:
            continue
        earlier = first.get(src.sha256)
        if earlier is None:
            first[src.sha256] = src
        else:
            src.status, src.note = STATUS_DUPLICATE, f"same as {earlier.name}"
    return sources


def check_upload_type(filename: str, head: bytes) -> str | None:
    """Plain-English reason an uploaded file is refused, or None. `head` = its first <= 4096 bytes."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext == ".doc":
        return "file type .doc is not supported; save it as .docx or PDF"
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        return f"file type {ext or 'unknown'} is not supported; use PDF, Word (.docx), text (.txt) or Excel (.xlsx)"
    if not head:
        return "the file is empty"
    if ext == ".pdf":
        ok = b"%PDF" in head[:1024]
    elif ext in (".docx", ".xlsx"):
        ok = head.startswith(b"PK\x03\x04")
    else:
        ok = b"\x00" not in head
    return None if ok else f"the file does not look like a real {ext} file"
