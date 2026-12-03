import json
import unittest
from unittest import mock

from app.langchain import awards
from app.langchain.components.awards_parser import entity_to_entry, entry_to_text

ENTITY = {
    "year": 2026, "awardId": 250, "bookId": 91944,
    "bookName": "ما أحمله معي  ",
    "authorId": 2040, "authorName_1": "مشعان المشعان", "authorName_2": " Mashaan Al-Mashaan",
    "categoryId": 12, "category_1": "جائزة اليوميات", "category_2": "Diaries Award",
    "isPublished": True, "isWinner": True,
}


class EntityToEntryTest(unittest.TestCase):
    def test_winner(self):
        entry = entity_to_entry(ENTITY)
        self.assertEqual(entry["title"], "ما أحمله معي")
        self.assertEqual(entry["author"], "Mashaan Al-Mashaan")
        self.assertEqual(entry["status"], "winner")
        self.assertEqual(entry["award"], "Ibn Batuta")
        self.assertEqual((entry["year"], entry["award_id"], entry["book_id"]), (2026, 250, 91944))
        self.assertIn("Author: Mashaan Al-Mashaan (مشعان المشعان)", entry_to_text(entry))
        self.assertIn("Category: Diaries Award (جائزة اليوميات)", entry_to_text(entry))

    def test_non_winner_and_fallbacks(self):
        entry = entity_to_entry({**ENTITY, "isWinner": False, "authorName_2": "", "category_2": None})
        self.assertEqual(entry["status"], "nominee")
        self.assertEqual(entry["author"], "مشعان المشعان")
        self.assertEqual(entry["category"], "جائزة اليوميات")

    def test_unusable(self):
        self.assertIsNone(entity_to_entry({**ENTITY, "year": None}))
        self.assertIsNone(entity_to_entry({**ENTITY, "bookName": "  "}))


def _response(body, status=200):
    r = mock.Mock(status_code=status)
    # The real API prefixes a byte-order mark and a space.
    r.content = ("﻿ " + json.dumps(body)).encode("utf-8")
    return r


def _page(entities, last, total=3):
    return {"entities": entities, "total": total, "isLastPage": last, "status": "true", "statusCode": 200}


class FetchAwardsYearTest(unittest.TestCase):
    def test_follows_pages_until_last(self):
        e = lambda i: {**ENTITY, "awardId": i}
        pages = [_page([e(1), e(2)], False), _page([e(3)], True)]
        with mock.patch.object(awards.requests, "get", side_effect=[_response(p) for p in pages]) as get:
            result = awards.fetch_awards_year(2026, "tok")
        self.assertEqual([r["awardId"] for r in result["records"]], [1, 2, 3])
        self.assertEqual(result["pages"], 2)
        self.assertEqual(get.call_args_list[1].kwargs["params"], {"year": 2026, "page": 2})
        self.assertEqual(get.call_args_list[1].kwargs["headers"], {"sessiontoken": "tok"})

    def test_stops_when_page_repeats(self):
        page = _page([ENTITY], False, total=None)
        with mock.patch.object(awards.requests, "get", side_effect=[_response(page)] * 3) as get:
            result = awards.fetch_awards_year(2026, "tok")
        self.assertEqual(len(result["records"]), 1)
        self.assertEqual(get.call_count, 2)

    def test_upstream_errors(self):
        for response in (_response({}, status=500), _response({"status": "false", "statusCode": 401})):
            with self.subTest(response=response), mock.patch.object(awards.requests, "get", return_value=response):
                with self.assertRaises(awards.AwardsSyncError) as ctx:
                    awards.fetch_awards_year(2026, "tok")
                self.assertEqual(ctx.exception.status_code, 502)


class SyncAwardsYearTest(unittest.TestCase):
    def test_no_records_changes_nothing(self):
        empty = {"records": [], "pages": 1, "total": 0}
        with mock.patch.object(awards, "fetch_awards_year", return_value=empty), \
             mock.patch.object(awards, "replace_year_entries") as replace:
            with self.assertRaises(awards.AwardsSyncError) as ctx:
                awards.sync_awards_year(2026, "bad")
        self.assertEqual(ctx.exception.status_code, 404)
        replace.assert_not_called()

    def test_skips_unpublished_and_other_years(self):
        records = [ENTITY, {**ENTITY, "isPublished": False}, {**ENTITY, "year": 2025},
                   {**ENTITY, "isWinner": False}]
        with mock.patch.object(awards, "fetch_awards_year",
                               return_value={"records": records, "pages": 1, "total": 4}), \
             mock.patch.object(awards, "get_vector_store"), \
             mock.patch.object(awards, "replace_year_entries", return_value=5) as replace:
            result = awards.sync_awards_year(2026, "tok")
        docs = replace.call_args.args[2]
        self.assertEqual(len(docs), 2)
        self.assertEqual(
            {k: result[k] for k in ("fetched", "skipped_unpublished", "skipped_invalid", "stored", "winners", "nominees", "replaced")},
            {"fetched": 4, "skipped_unpublished": 1, "skipped_invalid": 1, "stored": 2, "winners": 1, "nominees": 1, "replaced": 5},
        )


if __name__ == "__main__":
    unittest.main()
