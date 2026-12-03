import unittest

from app.langchain.components.awards_parser import (
    ENTRY_TYPE,
    TEXT_TYPE,
    build_documents,
    clean_text,
    parse_entries,
    summarize,
    years_in,
)

# How PyPDF extracts the awards PDF: words split by " \n \n", Arabic as
# presentation-form glyphs with the lam of lam-alef ligatures lost.
RAW_PAGE = (
    "The\n \nbook\n \nأﺣﺳن\n \nاﻟﺗﻘﺎﺳﯾم\n \nﻓﻲ\n \nﻣﻌرﻓﺔ\n \nاأﻗﺎﻟﯾم\n \nwritten\n \nby\n \n"
    "Shakir\n \nLaibi,\n \nwas\n \nnominated\n \nfor\n \nthe\n \nIbn\n \nBatuta\n \naward\n \n"
    "for\n \nthe\n \ncategory\n \nRealized\n \nJourney\n \nin\n \nthe\n \nyear\n \n2003.\n \n"
)


class CleanTextTest(unittest.TestCase):
    def test_cases(self):
        cases = [
            ("ﻣﻌرﻓﺔ\n \nاأﻗﺎﻟﯾم", "معرفة الأقاليم"),          # glyphs, Persian yeh, lost lam
            ("ﻣن اإﺳﻛﻧدرﯾﺔ", "من الإسكندرية"),
            ("اارﺗﺳﺎﻣﺎت", "الارتسامات"),
            ("ا ﻋﺷﺑﺔ", "لا عشبة"),                          # lone alef was "لا"
            ("ﺑﯾت ه اﻟﺣرام", "بيت الله الحرام"),              # lone heh was "الله"
            ("ﺛﺎث رﺣﺎت/رﺣﺎت", "ثلاث رحلات/رحلات"),
            ("رﺣﺎﻟﺔ ﺳﺎﻣﻲ", "رحالة سامي"),                     # real words untouched
            ("أﯾن ﺗذھب", "أين تذهب"),                        # Persian heh
            ("", ""),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(clean_text(raw), expected)


class ParseEntriesTest(unittest.TestCase):
    def test_pdf_page(self):
        entries, rest = parse_entries(clean_text(RAW_PAGE))
        self.assertEqual(rest, "")
        self.assertEqual(
            entries,
            [
                {
                    "title": "أحسن التقاسيم في معرفة الأقاليم",
                    "author": "Shakir Laibi",
                    "status": "nominee",
                    "award": "Ibn Batuta",
                    "category": "Realized Journey",
                    "year": 2003,
                }
            ],
        )

    def test_variants(self):
        text = (
            "The book رحلة written by Ali kanaan was nominated for the Ibn Batuta award "
            "for the category Realized Journey in the year 2004. "
            "خطوات في شنغهاي The book written by Mansoura Ez-Eldin, won the Ibn Batuta Award "
            "for the category The Contemporary Journey Award - The New Sinbad in the year 2021. "
            "The book رحلات written by Eisa Bakhit,i was nominated for the Ibn Batuta award "
            "for the category Realized Journey in the year 2017. "
            "عبد العزيز بن حميد written by ألفاظ الأطعمة The book was nominated for the "
            "Ibn Batuta award for the category Research Study Award in the year 2011."
        )
        entries, rest = parse_entries(text)
        self.assertEqual(rest, "")
        self.assertEqual(
            [(e["title"], e["author"], e["status"], e["year"]) for e in entries],
            [
                ("رحلة", "Ali kanaan", "nominee", 2004),            # no comma before status
                ("خطوات في شنغهاي", "Mansoura Ez-Eldin", "winner", 2021),  # title before "The book"
                ("رحلات", "Eisa Bakhiti", "nominee", 2017),          # stray comma in name
                ("ألفاظ الأطعمة", "عبد العزيز بن حميد", "nominee", 2011),  # RTL-swapped
            ],
        )
        self.assertEqual(entries[1]["category"], "The Contemporary Journey Award - The New Sinbad")


class BuildDocumentsTest(unittest.TestCase):
    def test_entries_and_other_text(self):
        intro = "The Ibn Battuta Award for Travel Literature is given every year. " * 5
        docs = build_documents([intro, RAW_PAGE])
        self.assertEqual([d.metadata["type"] for d in docs], [ENTRY_TYPE, TEXT_TYPE])
        self.assertEqual(docs[0].metadata["year"], 2003)
        self.assertIn("Nominee | 2003 |", docs[0].page_content)

    def test_entry_split_across_pages(self):
        half = len(RAW_PAGE) // 2
        docs = build_documents([RAW_PAGE[:half], RAW_PAGE[half:]])
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["author"], "Shakir Laibi")


class SummarizeTest(unittest.TestCase):
    def test_counts(self):
        def entry(status, year, category="Realized Journey"):
            return {"title": "t", "author": f"a{year}{status}", "status": status,
                    "award": "Ibn Batuta", "category": category, "year": year}

        summary = summarize(
            [entry("winner", 2003), entry("nominee", 2003), entry("winner", 2005, "Diaries Award")]
        )
        self.assertIn("Total winners (books that won): 2", summary)
        self.assertIn("Total nominees (nominated, did not win): 1", summary)
        self.assertIn("latest year in the data: 2005", summary)
        self.assertIn("years with no entries in between: 2004", summary)
        self.assertIn("- 2003: 1 winners / 1 nominees", summary)
        self.assertIn("- Diaries Award: 1 winners / 0 nominees", summary)
        self.assertEqual(summarize([]), "No award entries are stored.")


class YearsInTest(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(years_in("winners of 2024 and 2025?"), [2024, 2025])
        self.assertEqual(years_in("الفائزون في ٢٠٢٣"), [2023])
        self.assertEqual(years_in("how many winners till date?"), [])
        self.assertEqual(years_in("book 12025"), [])


if __name__ == "__main__":
    unittest.main()


class AuthorIndexTest(unittest.TestCase):
    def test_repeat_authors_only(self):
        from app.langchain.components.awards_parser import author_index

        def entry(author, year, status, title):
            return {"title": title, "author": author, "author_ar": "", "status": status,
                    "award": "Ibn Batuta", "category": "Diaries Award", "year": year}

        index = author_index([
            entry("Farouq Yousef", 2026, "winner", "b"),
            entry("Farouq Yousef ", 2007, "winner", "a"),
            entry("farouq yousef", 2017, "nominee", "c"),
            entry("Osama Alaysa", 2026, "winner", "d"),
        ])
        self.assertIn("- Farouq Yousef: 3 entries, 2 wins. 2007 Winner, Diaries Award: a; "
                      "2017 Nominee, Diaries Award: c; 2026 Winner, Diaries Award: b", index)
        self.assertNotIn("Osama", index)
        self.assertIn("Authors not listed here have exactly one entry", index)
        self.assertIn("Authors who won more than once: 1 (Farouq Yousef)", summarize([
            entry("Farouq Yousef", 2026, "winner", "b"), entry("Farouq Yousef", 2007, "winner", "a"),
            entry("Osama Alaysa", 2026, "winner", "d")]))
