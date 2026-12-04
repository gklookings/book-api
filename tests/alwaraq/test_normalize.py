import unittest

from app.langchain.alwaraq_lib.normalize import (
    detect_language,
    normalize_arabic,
    normalize_for_match,
)


class NormalizeArabicTest(unittest.TestCase):
    def test_cases(self):
        cases = [
            ("مُحَمَّدٌ", "محمد"),                 # tashkeel
            ("الكتـــاب", "الكتاب"),               # tatweel
            ("أحمد إبراهيم آدم ٱلله", "احمد ابراهيم ادم الله"),  # alef forms
            ("مصطفى", "مصطفي"),                   # alef maqsura
            ("مدينة", "مدينه"),                   # ta marbuta
            ("مؤمن بئر", "مومن بير"),              # hamza carriers
            ("سنة ٧٢٥ و۱۲", "سنه 725 و12"),        # Arabic-Indic / Persian digits
            ("  سمرقند \n\t بخارى ", "سمرقند بخاري"),
            ("", ""),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_arabic(raw), expected)

    def test_match_normalization_strips_punctuation(self):
        self.assertEqual(normalize_for_match("قالَ: «دخلنا القاهرة»، وهي..."), "قال دخلنا القاهره وهي")

    def test_detect_language(self):
        self.assertEqual(detect_language("ماذا كتب ابن بطوطة عن الصين؟"), "ar")
        self.assertEqual(detect_language("What did Ibn Battuta write about China?"), "en")
        self.assertEqual(detect_language(""), "ar")


if __name__ == "__main__":
    unittest.main()


class LifeEventQuestionTest(unittest.TestCase):
    def test_death_birth_and_burial_questions(self):
        from app.langchain.alwaraq_lib.normalize import is_life_event_question
        for q in ("متى توفي ابن سينا؟", "ومتى تُوُفِّيَ؟", "وأين دفن؟", "متى وُلد المتنبي؟",
                  "When did he die?", "Where was Ibn Battuta born?"):
            self.assertTrue(is_life_event_question(q), q)
        for q in ("ما هي معلومات الكتاب؟", "ماذا قال عن مدينة الزيتون؟", "ما الولد الصالح؟", "Who was Ibn Sina?"):
            self.assertFalse(is_life_event_question(q), q)
