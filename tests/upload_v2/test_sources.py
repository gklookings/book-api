"""Tests for app.langchain.alwaraq_lib.ingest_sources (chromadbUploadPlan.md §5.1-5.2). No network."""

import json
import os
import re
import tempfile
import unittest
import zipfile
from unittest import mock

import requests

from app.langchain.alwaraq_lib import ingest_sources as s
from app.langchain.alwaraq_lib.ingest_types import (
    KIND_ALWARAQ_PDF,
    KIND_UPLOAD,
    STATUS_DOWNLOAD_FAILED,
    STATUS_DUPLICATE,
    STATUS_OK,
    STATUS_SCANNED,
    STATUS_TOO_LARGE,
    STATUS_UNREADABLE,
    STATUS_UNSUPPORTED,
    IngestError,
    Source,
)

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "upload_v2")


def _fixture_bytes(name: str) -> bytes:
    with open(os.path.join(FIX, name), "rb") as fh:
        return fh.read()


ALLPAGES = _fixture_bytes("91966_allpages.json")
NGINX = _fixture_bytes("allpages_nginx_error.html")


class FakeResponse:
    def __init__(self, content=b"", status_code=200, headers=None, chunk=None):
        self.content = content if isinstance(content, bytes) else content.encode("utf-8")
        self.status_code = status_code
        self.headers = headers or {}
        self._chunk = chunk

    def iter_content(self, size):
        step = self._chunk or size
        for i in range(0, len(self.content), step):
            yield self.content[i:i + step]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _allpages_without(pages_to_drop: set[int]) -> bytes:
    """The real reply with some pages' markers and text removed."""
    data = json.loads(ALLPAGES.decode("utf-8"), strict=False)
    parts = re.split(r"(Page Number\s*:\s*\d+)", data["fullBookPages"])
    keep = [parts[0]]
    for i in range(1, len(parts) - 1, 2):
        n = int(re.search(r"\d+", parts[i]).group())
        if n not in pages_to_drop:
            keep += [parts[i], parts[i + 1]]
    data["fullBookPages"] = "".join(keep)
    return json.dumps(data).encode("utf-8")


def _page_reply(n: int) -> FakeResponse:
    return FakeResponse(json.dumps({"pageStriped": f"text &amp; of\n page {n}", "status": True}))


class Router:
    """A fake requests.get: replies by URL, records the calls."""

    def __init__(self, allpages=(), page=None):
        self.allpages = list(allpages)   # replies (or exceptions) for successive all-pages calls
        self.page = page or _page_reply
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append(url)
        if "json_bookallpages.php" in url:
            reply = self.allpages.pop(0) if len(self.allpages) > 1 else self.allpages[0]
            if isinstance(reply, Exception):
                raise reply
            return reply
        if "json_bookpage.php" in url:
            n = int(re.search(r"page=(\d+)", url).group(1))
            reply = self.page(n)
            if isinstance(reply, Exception):
                raise reply
            return reply
        raise AssertionError(f"unexpected URL {url}")

    def page_calls(self):
        return sorted(int(re.search(r"page=(\d+)", u).group(1)) for u in self.calls if "json_bookpage.php" in u)

    def allpages_calls(self):
        return sum(1 for u in self.calls if "json_bookallpages.php" in u)


class _NoSleep(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(s, "_sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def route(self, router):
        patcher = mock.patch.object(s.requests, "get", router)
        patcher.start()
        self.addCleanup(patcher.stop)
        return router


class TestParseFullBookPages(unittest.TestCase):
    def test_real_reply(self):
        data = json.loads(ALLPAGES.decode("utf-8"), strict=False)
        pages, before = s.parse_full_book_pages(data["fullBookPages"])
        self.assertEqual(len(pages), 119)
        self.assertEqual(sorted(pages), list(range(1, 120)))
        self.assertTrue(pages[1].startswith("Andersen’s Fairy Tales"))
        self.assertEqual(before, "")
        self.assertTrue(all("  " not in t and "\n" not in t for t in pages.values()))

    def test_unescape_repeat_and_before(self):
        pages, before = s.parse_full_book_pages(
            "intro\n Page Number : 1 a &amp;\n\tb Page Number:2 c Page Number :  1 d"
        )
        self.assertEqual(before, "intro")
        self.assertEqual(pages, {1: "a & b d", 2: "c"})


class TestFetchAlwaraqText(_NoSleep):
    def test_real_reply_in_one_call(self):
        router = self.route(Router([FakeResponse(ALLPAGES)]))
        seen = []
        w = s.fetch_alwaraq_text("91966", 119, progress=lambda p, d: seen.append(p))
        self.assertEqual(router.allpages_calls(), 1)
        self.assertEqual(router.page_calls(), [])
        self.assertEqual(w.via, "allpages")
        self.assertEqual(w.total_pages, 119)
        self.assertEqual(sorted(w.pages), list(range(1, 120)))
        self.assertTrue(w.pages[1].startswith("Andersen’s Fairy Tales"))
        self.assertEqual(w.fetched_per_page, [])
        self.assertEqual(w.pdf_urls, [
            "https://alwaraqapi.electronicvillage.org/PDFbooks/91966-1.pdf",
            "https://alwaraqapi.electronicvillage.org/PDFbooks/91966-2.pdf",
        ])
        self.assertEqual(w.meta, {"name": "Andersen's Fairy Tales", "author": "Hans Christian Andersen"})
        self.assertEqual(w.warnings, [])
        self.assertTrue(w.has_text)
        self.assertIn(100, seen)
        self.assertLessEqual(len(seen), 6)
        self.sleep.assert_not_called()

    def test_retry_after_nginx_page(self):
        router = self.route(Router([FakeResponse(NGINX, 502), FakeResponse(NGINX), FakeResponse(ALLPAGES)]))
        w = s.fetch_alwaraq_text("91966", 119)
        self.assertEqual(router.allpages_calls(), 3)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [5, 30])
        self.assertEqual(w.via, "allpages")
        self.assertEqual(len(w.pages), 119)

    def test_status_false_counts_as_failure(self):
        bad = FakeResponse(json.dumps({"status": False, "errormessage": "No records"}))
        router = self.route(Router([bad, FakeResponse(ALLPAGES)]))
        w = s.fetch_alwaraq_text("91966", 119)
        self.assertEqual(router.allpages_calls(), 2)
        self.assertEqual(w.via, "allpages")

    def test_missing_pages_fetched_one_by_one(self):
        router = self.route(Router([FakeResponse(_allpages_without({7, 50, 119}))]))
        w = s.fetch_alwaraq_text("91966", 119)
        self.assertEqual(router.page_calls(), [7, 50, 119])
        self.assertEqual(w.via, "allpages+perpage")
        self.assertEqual(w.fetched_per_page, [7, 50, 119])
        self.assertEqual(w.pages[50], "text & of page 50")
        self.assertEqual(sorted(w.pages), list(range(1, 120)))
        self.assertTrue(any("7, 50, 119" in x for x in w.warnings))

    def test_all_failed_then_per_page(self):
        def page(n):
            return FakeResponse("No records Fetched") if n == 2 else _page_reply(n)
        router = self.route(Router([FakeResponse(NGINX)], page=page))
        w = s.fetch_alwaraq_text("5", 4)
        self.assertEqual(router.allpages_calls(), 3)
        self.assertEqual(router.page_calls(), [1, 2, 3, 4])
        self.assertEqual(w.via, "perpage")
        self.assertEqual(w.pages, {1: "text & of page 1", 2: "", 3: "text & of page 3", 4: "text & of page 4"})
        self.assertEqual(w.pdf_urls, [])
        self.assertTrue(w.warnings)

    def test_page_retried_once(self):
        tries = {}

        def page(n):
            tries[n] = tries.get(n, 0) + 1
            if n == 3 and tries[n] == 1:
                return requests.ConnectionError("boom")
            return _page_reply(n)
        self.route(Router([requests.ConnectionError("down")], page=page))
        w = s.fetch_alwaraq_text("5", 3)
        self.assertEqual(tries[3], 2)
        self.assertEqual(w.pages[3], "text & of page 3")

    def test_total_failure(self):
        self.route(Router([FakeResponse(NGINX)], page=lambda n: FakeResponse(NGINX, 502)))
        with self.assertRaises(IngestError) as ctx:
            s.fetch_alwaraq_text("5", 12)
        msg = str(ctx.exception)
        self.assertTrue(msg.startswith("Alwaraq did not return pages 1, 2, 3"))
        self.assertIn("10", msg)
        self.assertIn("2 more", msg)

    def test_highest_marker_larger_than_total(self):
        reply = {"status": True, "name": "B", "author": "A", "bookPDFs": [],
                 "fullBookPages": "Page Number : 1 one Page Number : 2 two Page Number : 3 three"}
        router = self.route(Router([FakeResponse(json.dumps(reply))]))
        w = s.fetch_alwaraq_text("5", 2)
        self.assertEqual(w.total_pages, 3)
        self.assertEqual(w.pages, {1: "one", 2: "two", 3: "three"})
        self.assertTrue(any("up to 3" in x for x in w.warnings))
        self.assertEqual(router.page_calls(), [])

    def test_raw_control_characters(self):
        raw = b'{"status": true, "fullBookPages": "Page Number : 1 a\x01b\tc", "bookPDFs": []}'
        self.route(Router([FakeResponse(raw)]))
        w = s.fetch_alwaraq_text("5", 1)
        self.assertEqual(w.pages[1], "a\x01b c")


class TestBookEntity(_NoSleep):
    def test_found(self):
        reply = FakeResponse(json.dumps({"entities": [{"bookId": 91966, "totalpages": 119}]}))
        with mock.patch.object(s.requests, "get", return_value=reply) as get:
            self.assertEqual(s.book_entity("91966", 2)["totalpages"], 119)
        self.assertIn("bookId=91966&language=2", get.call_args.args[0])

    def test_not_on_alwaraq(self):
        reply = FakeResponse(json.dumps({"entities": [{"bookId": 1}]}))
        with mock.patch.object(s.requests, "get", return_value=reply):
            with self.assertRaisesRegex(IngestError, "Book 91966 is not on Alwaraq"):
                s.book_entity("91966", 2)

    def test_unreachable(self):
        with mock.patch.object(s.requests, "get", return_value=FakeResponse(NGINX)) as get:
            with self.assertRaisesRegex(IngestError, "could not be reached"):
                s.book_entity("91966", 1)
        self.assertEqual(get.call_count, 3)


class TestCleanPages(unittest.TestCase):
    def test_dehyphenation(self):
        out = s.clean_pages(["ob-\nserve the well-known ex -\ncessively\tdash -\nAnna 12-\n13 Ä-\nä"], False)
        self.assertEqual(out, ["observe the well-known excessively dash - Anna 12- 13 Ää"])

    def test_headers_and_footers_removed(self):
        words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
        pages = [f"My Book Title\nBody text about {w} is here.\nPage {i}" for i, w in enumerate(words, 1)]
        pages[3] = "  My   Book Title \nPAGE  4\nA line with the word con-\ntinued.\n\x18\x18"
        out = s.clean_pages(pages, True)
        self.assertEqual(out[0], "Body text about alpha is here.")
        self.assertEqual(out[3], "A line with the word continued.")

    def test_header_followed_by_a_glyph_instead_of_a_line_break(self):
        # pypdf 4.2 (the server's) gives "Andersen’s Fairy Tales \x18only be pleased …" for 91966-2.pdf:
        # no line break after the running header, only a page-number glyph.
        words = "alpha bravo charlie delta echo foxtrot golf hotel".split()
        pages = [f"Andersen’s Fairy Tales \x18{w} text goes on here \n{w} ends" for w in words]
        pages[2] = "plain page without the header \x18\ncharlie ends"
        pages[4] = "word\x18joined stays one line \necho ends"
        out = s.clean_pages(pages, True)
        self.assertEqual(out[0], "alpha text goes on here alpha ends")
        self.assertEqual(out[2], "plain page without the header charlie ends")
        self.assertEqual(out[4], "word joined stays one line echo ends")

    def test_header_with_page_number_glued_to_the_text(self):
        # pypdf 4.2 on 91966-2.pdf: most pages read "Andersen’s Fairy Tales 10‘Ah, if it were …".
        fruit = ["apple", "banana", "cherry", "damson", "elder", "fig", "grape", "hazel", "iris", "juniper"]
        pages = [f"Andersen’s Fairy Tales\nbody of the story about {f}" for f in fruit[:3]]
        pages += [f"Andersen’s Fairy Tales {n}‘Ah, a page about {f}\nmore {f}" for n, f in zip(range(10, 17), fruit[3:])]
        pages += [f"Another page about {f} starts here\nend of {f}" for f in fruit]
        out = s.clean_pages(pages, True)
        self.assertEqual(out[0], "body of the story about apple")
        self.assertEqual(out[3], "‘Ah, a page about damson more damson")
        self.assertEqual(out[12], "Another page about cherry starts here end of cherry")

    def test_page_number_remnants_at_the_top_of_pages_removed(self):
        # pypdf 4.2 on 91966-2.pdf: "\x181II. What Happened" (page 21, the 2 drawn as a glyph),
        # "11care of the pigs", "Andersen’s Fairy Tales 1\x180Seventh Story".
        fruit = ["apple", "banana", "cherry", "damson", "elder", "fig", "grape", "hazel", "iris", "juniper"]
        pages = [f"Andersen’s Fairy Tales\nstory about {f}" for f in fruit[:3]]
        pages += ["\x181II. What Happened to\nthe Councillor", "11care of the pigs\nfor him",
                  "Andersen’s Fairy Tales 1\x180Seventh Story. What Took\nplace", "7 dwarfs\nlived"]
        pages += [f"A page about {f}\nends here {f}" for f in fruit[3:5]]  # 4 of 9 pages start with a number
        out = s.clean_pages(pages, True)
        self.assertEqual(out[3:7], ["II. What Happened to the Councillor", "care of the pigs for him",
                                    "Seventh Story. What Took place", "dwarfs lived"])
        self.assertEqual(out[7], "A page about damson ends here damson")

    def test_a_few_pages_starting_with_a_number_are_kept(self):
        fruit = ["apple", "banana", "cherry", "damson", "elder", "fig", "grape", "hazel", "iris", "juniper"]
        pages = [f"Andersen’s Fairy Tales\nstory about {f}" for f in fruit]
        pages[5] = "1914 was the year\nof the war"
        self.assertEqual(s.clean_pages(pages, True)[5], "1914 was the year of the war")

    def test_split_first_letters_joined_when_the_word_exists(self):
        # pypdf 6 on 91966-2.pdf: "M any years ago", "T here was once a poor Prince".
        pages = ["THE EMPEROR’S NEW CLOTHES M any years ago, there was an Emperor",
                 "THE SWINEHERD T here was once a poor Prince. There were many.",
                 "S uddenly it stopped, quite suddenly."]
        out = s.clean_pages(pages, False)
        self.assertEqual(out, ["THE EMPEROR’S NEW CLOTHES Many years ago, there was an Emperor",
                               "THE SWINEHERD There was once a poor Prince. There were many.",
                               "Suddenly it stopped, quite suddenly."])

    def test_real_one_letter_words_kept(self):
        pages = ["B is for bear, and C was the cat.", "A new day. I am here. O ye of little faith.",
                 "Vitamin D and the K value of x."]
        self.assertEqual(s.clean_pages(pages, False), pages)

    def test_phrase_never_on_its_own_line_is_kept(self):
        # Many pages starting with the same words is not enough: it must also stand alone somewhere.
        fruit = ["apple", "banana", "cherry", "damson", "elder", "fig", "grape", "hazel", "iris", "juniper"]
        pages = [f"Said the Prophet, peace be upon him: a long saying about {f}\nnext {f}" for f in fruit]
        out = s.clean_pages(pages, True)
        self.assertEqual(out[0], "Said the Prophet, peace be upon him: a long saying about apple next apple")

    def test_long_or_rare_lines_kept(self):
        long_line = "one two three four five six seven eight nine"
        pages = [f"{long_line}\nunique {i}" for i in range(6)]
        pages[0] += "\nrare header"
        out = s.clean_pages(pages, True)
        self.assertTrue(all(p.startswith(long_line) for p in out))
        self.assertIn("rare header", out[0])

    def test_no_header_removal_for_few_pages_or_files(self):
        pages = ["Title\nA", "Title\nB", "Title\nC", "Title\nD"]
        self.assertEqual(s.clean_pages(pages, True), ["Title A", "Title B", "Title C", "Title D"])
        self.assertEqual(s.clean_pages(["Title\nA"] * 6, False), ["Title A"] * 6)

    def test_real_pdf_pages(self):
        with open(os.path.join(FIX, "91966-2_pages.json"), encoding="utf-8") as fh:
            pages = json.load(fh)
        out = s.clean_pages(pages, True)
        self.assertEqual(len(out), len(pages))
        self.assertFalse(any("Andersen’s Fairy Tales" in p for p in out[1:]))
        self.assertIn("so excessively fond", out[1])
        self.assertTrue(all("\t" not in p and "\n" not in p for p in out))


class TestReadFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_pdf_with_text(self):
        src = s.read_file(os.path.join(FIX, "91966-2_first3pages.pdf"), "91966-2.pdf", KIND_ALWARAQ_PDF)
        self.assertEqual(src.status, STATUS_OK)
        self.assertTrue(src.paginated)
        self.assertEqual(len(src.pages), 3)
        self.assertIn("excessively fond of new clothes", src.pages[1])
        self.assertEqual(len(src.sha256), 64)
        self.assertEqual(src.size_bytes, os.path.getsize(os.path.join(FIX, "91966-2_first3pages.pdf")))
        self.assertTrue(src.usable)

    def test_scanned_pdf(self):
        src = s.read_file(os.path.join(FIX, "91971-1_first3pages_scanned.pdf"), "91971-1.pdf", KIND_ALWARAQ_PDF)
        self.assertEqual(src.status, STATUS_SCANNED)
        self.assertEqual(src.note, "no text layer (scanned images)")
        self.assertFalse(src.usable)

    def test_broken_pdf(self):
        with open(self.path("bad.pdf"), "wb") as fh:
            fh.write(b"%PDF-1.4 this is not really a pdf")
        src = s.read_file(self.path("bad.pdf"), "upload: bad.pdf", KIND_UPLOAD)
        self.assertEqual(src.status, STATUS_UNREADABLE)
        self.assertTrue(src.note)

    def test_missing_file(self):
        src = s.read_file(self.path("nope.pdf"), "nope.pdf", KIND_UPLOAD)
        self.assertEqual(src.status, STATUS_UNREADABLE)

    def test_docx(self):
        doc = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:r><w:t>First paragraph</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Second para-</w:t></w:r></w:p><w:p><w:r><w:t>graph here</w:t></w:r></w:p>'
            '</w:body></w:document>'
        )
        with zipfile.ZipFile(self.path("notes.docx"), "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("word/document.xml", doc)
        src = s.read_file(self.path("notes.docx"), "upload: notes.docx", KIND_UPLOAD)
        self.assertEqual(src.status, STATUS_OK)
        self.assertFalse(src.paginated)
        self.assertEqual(len(src.pages), 1)
        self.assertIn("First paragraph", src.pages[0])
        self.assertIn("graph here", src.pages[0])

    def test_txt_encodings(self):
        with open(self.path("a.txt"), "wb") as fh:
            fh.write("﻿مرحبا\tبالعالم\n\nline".encode("utf-8"))
        src = s.read_file(self.path("a.txt"), "upload: a.txt", KIND_UPLOAD)
        self.assertEqual(src.pages, ["مرحبا بالعالم line"])
        with open(self.path("b.txt"), "wb") as fh:
            fh.write("مرحبا".encode("cp1256"))
        self.assertEqual(s.read_file(self.path("b.txt"), "b", KIND_UPLOAD).pages, ["مرحبا"])

    def test_xlsx(self):
        main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
        with zipfile.ZipFile(self.path("t.xlsx"), "w") as zf:
            zf.writestr("xl/workbook.xml",
                        f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
                        '<sheet name="Second" sheetId="2" r:id="rId2"/>'
                        '<sheet name="First" sheetId="1" r:id="rId1"/></sheets></workbook>')
            zf.writestr("xl/_rels/workbook.xml.rels",
                        f'<Relationships xmlns="{pkg}">'
                        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                        '<Relationship Id="rId2" Target="/xl/worksheets/sheet2.xml"/></Relationships>')
            zf.writestr("xl/sharedStrings.xml",
                        f'<sst xmlns="{main}"><si><t>Hello</t></si>'
                        '<si><r><t>rich </t></r><r><t>text</t></r></si></sst>')
            zf.writestr("xl/worksheets/sheet1.xml",
                        f'<worksheet xmlns="{main}"><sheetData>'
                        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c></row>'
                        '<row r="2"><c r="A2" t="inlineStr"><is><t>inline words</t></is></c></row>'
                        '</sheetData></worksheet>')
            zf.writestr("xl/worksheets/sheet2.xml",
                        f'<worksheet xmlns="{main}"><sheetData>'
                        '<row r="1"><c r="A1" t="s"><v>1</v></c></row></sheetData></worksheet>')
        src = s.read_file(self.path("t.xlsx"), "upload: t.xlsx", KIND_UPLOAD)
        self.assertEqual(src.status, STATUS_OK)
        self.assertEqual(src.pages, ["rich text Hello 42 inline words"])

    def test_unsupported(self):
        with open(self.path("x.rtf"), "wb") as fh:
            fh.write(b"{\\rtf1}")
        src = s.read_file(self.path("x.rtf"), "upload: x.rtf", KIND_UPLOAD)
        self.assertEqual(src.status, STATUS_UNSUPPORTED)
        self.assertIsNotNone(src.sha256)


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_ok(self):
        with mock.patch.object(s.requests, "get", return_value=FakeResponse(b"%PDF-data", chunk=3)) as get:
            path, status, note = s.download_file("https://x.org/PDFbooks/91966-2.pdf", self.tmp.name)
        self.assertEqual((status, note), (STATUS_OK, None))
        self.assertEqual(os.path.basename(path), "91966-2.pdf")
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), b"%PDF-data")
        self.assertEqual(get.call_args.kwargs["timeout"], s.DOWNLOAD_TIMEOUT)
        self.assertTrue(get.call_args.kwargs["stream"])

    def test_name_sanitised(self):
        with mock.patch.object(s.requests, "get", return_value=FakeResponse(b"x")):
            path, _, _ = s.download_file("https://x.org/a/..%2F..%2Fevil name.pdf", self.tmp.name)
        self.assertEqual(os.path.dirname(path), self.tmp.name)
        self.assertNotIn(" ", os.path.basename(path))

    def test_too_large_while_streaming(self):
        with mock.patch.object(s, "MAX_FILE_BYTES", 10), \
                mock.patch.object(s.requests, "get", return_value=FakeResponse(b"a" * 25, chunk=4)):
            path, status, note = s.download_file("https://x.org/big.pdf", self.tmp.name)
        self.assertIsNone(path)
        self.assertEqual(status, STATUS_TOO_LARGE)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_too_large_by_header(self):
        reply = FakeResponse(b"a", headers={"Content-Length": str(400 * 1024 * 1024)})
        with mock.patch.object(s.requests, "get", return_value=reply):
            _, status, _ = s.download_file("https://x.org/big.pdf", self.tmp.name)
        self.assertEqual(status, STATUS_TOO_LARGE)

    def test_http_error_and_network_error(self):
        with mock.patch.object(s.requests, "get", return_value=FakeResponse(NGINX, 404)):
            path, status, note = s.download_file("https://x.org/a.pdf", self.tmp.name)
        self.assertEqual((path, status, note), (None, STATUS_DOWNLOAD_FAILED, "HTTP 404"))
        with mock.patch.object(s.requests, "get", side_effect=requests.ConnectTimeout("t")):
            path, status, note = s.download_file("https://x.org/a.pdf", self.tmp.name)
        self.assertEqual((path, status), (None, STATUS_DOWNLOAD_FAILED))
        self.assertTrue(note)

    def test_fetch_alwaraq_pdfs(self):
        good = _fixture_bytes("91966-2_first3pages.pdf")

        def get(url, **kw):
            return FakeResponse(good) if url.endswith("91966-2.pdf") else FakeResponse(b"", 404)
        urls = ["https://x.org/PDFbooks/91966-1.pdf", "https://x.org/PDFbooks/91966-2.pdf"]
        with mock.patch.object(s.requests, "get", side_effect=get):
            out = s.fetch_alwaraq_pdfs(urls, self.tmp.name)
        self.assertEqual([x.name for x in out], ["91966-1.pdf", "91966-2.pdf"])
        self.assertEqual(out[0].status, STATUS_DOWNLOAD_FAILED)
        self.assertEqual(out[0].pages, [])
        self.assertEqual(out[1].status, STATUS_OK)
        self.assertEqual(out[1].kind, KIND_ALWARAQ_PDF)
        self.assertEqual(len(out[1].pages), 3)


class TestDedupe(unittest.TestCase):
    def test_later_copy_marked(self):
        a = Source("91966-1.pdf", KIND_ALWARAQ_PDF, ["x"], True, sha256="aaa")
        b = Source("91966-2.pdf", KIND_ALWARAQ_PDF, ["y"], True, sha256="bbb")
        c = Source("upload: book.pdf", KIND_UPLOAD, ["x"], True, sha256="aaa")
        d = Source("91966-3.pdf", KIND_ALWARAQ_PDF, [], True, status=STATUS_DOWNLOAD_FAILED)
        e = Source("upload: other.pdf", KIND_UPLOAD, [], True, status=STATUS_DOWNLOAD_FAILED)
        out = s.dedupe_sources([a, b, c, d, e])
        self.assertEqual([x.name for x in out], [a.name, b.name, c.name, d.name, e.name])
        self.assertEqual([x.status for x in out[:3]], [STATUS_OK, STATUS_OK, STATUS_DUPLICATE])
        self.assertEqual(c.note, "same as 91966-1.pdf")
        self.assertEqual(e.status, STATUS_DOWNLOAD_FAILED)


class TestCheckUploadType(unittest.TestCase):
    def test_ok(self):
        self.assertIsNone(s.check_upload_type("Book.PDF", b"\n%PDF-1.7 ..."))
        self.assertIsNone(s.check_upload_type("a.docx", b"PK\x03\x04rest"))
        self.assertIsNone(s.check_upload_type("a.xlsx", b"PK\x03\x04rest"))
        self.assertIsNone(s.check_upload_type("a.txt", "نص".encode("utf-8")))

    def test_doc(self):
        self.assertEqual(s.check_upload_type("old.DOC", b"\xd0\xcf\x11\xe0"),
                         "file type .doc is not supported; save it as .docx or PDF")

    def test_other_types(self):
        self.assertEqual(s.check_upload_type("a.exe", b"MZ"),
                         "file type .exe is not supported; use PDF, Word (.docx), text (.txt) or Excel (.xlsx)")
        self.assertEqual(s.check_upload_type("noext", b"x"),
                         "file type unknown is not supported; use PDF, Word (.docx), text (.txt) or Excel (.xlsx)")

    def test_content_mismatch(self):
        self.assertEqual(s.check_upload_type("a.pdf", b"<html>not a pdf</html>"),
                         "the file does not look like a real .pdf file")
        self.assertEqual(s.check_upload_type("a.pdf", b" " * 1100 + b"%PDF"),
                         "the file does not look like a real .pdf file")
        self.assertEqual(s.check_upload_type("a.docx", b"%PDF-1.4"),
                         "the file does not look like a real .docx file")
        self.assertEqual(s.check_upload_type("a.txt", b"abc\x00def"),
                         "the file does not look like a real .txt file")

    def test_empty(self):
        self.assertEqual(s.check_upload_type("a.pdf", b""), "the file is empty")


if __name__ == "__main__":
    unittest.main()
