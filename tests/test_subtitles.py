"""Unit tests for the subtitle layout and normalization pipeline."""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcribe as t


def words_from_text(parts: list[str], step: float = 0.3) -> list[dict[str, object]]:
    """Give each token a sequential timestamp."""
    words: list[dict[str, object]] = []
    now = 0.0
    for part in parts:
        words.append({"text": part, "timestamp": (now, now + step)})
        now += step
    return words


class SubtitlePipelineTests(unittest.TestCase):
    def test_join_words(self) -> None:
        self.assertEqual(t._join_words(["Hello", "world"]), "Hello world")
        self.assertEqual(
            t._join_words(["Cohere", "API", "を", "使う"]),
            "Cohere APIを使う",
        )
        self.assertEqual(t._join_words(["你好", "世界"]), "你好世界")
        self.assertEqual(t._join_words(["你好", "，", "世界", "！"]), "你好，世界！")
        self.assertEqual(t._join_words(["3", ".", "14"], cjk=False), "3 . 14")

    def test_abbreviation_aware_sentence_detection(self) -> None:
        for token in ("Dr.", "Mr.", "U.S.", "A.", "e.g.", "Ph.D.", "etc.", "1."):
            self.assertFalse(t._has_sentence_end(token), token)
        for token in ("hello.", "hello?", "Done!", "終わり。", "Wait…"):
            self.assertTrue(t._has_sentence_end(token), token)
        self.assertFalse(t._has_sentence_end("彼はU.S."))

    def test_word_segmentation_abbreviations_and_interjections(self) -> None:
        words = words_from_text(
            ["Dr.", "Smith", "went", "to", "the", "U.S.", "He", "said", "hello."]
        )
        segments = t.words_to_segments(words, "en")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "Dr. Smith went to the U.S. He said hello.")
        self.assertEqual(segments[0].start, 0.0)
        self.assertAlmostEqual(segments[0].end, 2.7)

        interjection = words_from_text(["Wait.", "I", "need", "help."])
        seg_inter = t.words_to_segments(interjection, "en")
        self.assertEqual(len(seg_inter), 1)
        self.assertEqual(seg_inter[0].text, "Wait. I need help.")

    def test_word_segmentation_punctuation_and_unaligned_words(self) -> None:
        punct_words = [
            {"text": "Hello", "timestamp": (0.0, 0.4)},
            {"text": ",", "timestamp": (0.4, 0.45)},
            {"text": "world", "timestamp": (0.45, 0.9)},
            {"text": ".", "timestamp": (0.9, 0.95)},
        ]
        segments = t.words_to_segments(punct_words, "en")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "Hello, world.")

        unaligned = t.words_to_segments(
            [
                {"text": "Hello", "timestamp": None},
                {"text": "world", "timestamp": (0.0, 0.5)},
                {"text": "again.", "timestamp": (0.5, 1.0)},
            ],
            "en",
        )
        self.assertIn("Hello world again.", " ".join(cue.text for cue in unaligned))

        # No usable timestamps should return [] so callers fall back cleanly.
        self.assertEqual(
            t.words_to_segments([{"text": "Hello", "timestamp": None}], "en"),
            [],
        )

        # Standalone punctuation after a long silence must not stretch the prior cue.
        flushed = t.words_to_segments(
            [
                {"text": "First", "timestamp": (0.0, 0.4)},
                {"text": "cue", "timestamp": (0.4, 0.8)},
                {"text": "done.", "timestamp": (0.8, 1.2)},
                {"text": "!", "timestamp": (4.0, 4.1)},
            ],
            "en",
            max_gap=1.0,
        )
        self.assertEqual(flushed[0].text, "First cue done.!")
        self.assertAlmostEqual(flushed[0].end, 1.2)

    def test_wrapping_latin_and_cjk(self) -> None:
        latin = (
            "This is a deliberately long subtitle line that should wrap into two "
            "balanced lines."
        )
        wrapped = t._wrap_text(latin, "en")
        lines = wrapped.split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(t._visual_width(line) <= t.LATIN_LINE_WIDTH for line in lines))
        self.assertTrue(all(len(line.split()) > 1 for line in lines))

        cjk = "これは日本語の字幕でとても長い文章なので二行に分割する必要が"
        wrapped_cjk = t._wrap_text(cjk, "ja")
        cjk_lines = wrapped_cjk.split("\n")
        self.assertEqual(len(cjk_lines), 2)
        self.assertTrue(all(t._visual_width(line) <= t.CJK_LINE_WIDTH for line in cjk_lines))
        self.assertTrue(all(len(line) <= 15 for line in cjk_lines))

    def test_sanitizing(self) -> None:
        self.assertEqual(t._sanitize_text("  a\n\n b\tc  "), "a b c")
        self.assertEqual(t._sanitize_text("<5% and >90%"), "<5% and >90%")
        self.assertEqual(t._sanitize_cue_text("<5% and >90%"), "‹5% and ›90%")
        self.assertEqual(t._sanitize_cue_text("one\ntwo\nthree"), "one\ntwo")

    def test_normalize_segments_timing_and_wrapping(self) -> None:
        raw = [
            t.Segment(0.0, 1.2, "  Hello   world. "),
            t.Segment(1.1, 1.8, "This overlaps the previous cue."),
            t.Segment(
                3.0,
                12.0,
                "This segment is far too long and must be divided into several cues so that viewers can read it comfortably.",
            ),
            t.Segment(12.0, 12.0, "   "),
            t.Segment(13.0, 13.1, "<short> cue"),
            t.Segment(18.5, 20.0, "The last cue runs past the end of the media."),
        ]
        normalized = t.normalize_segments(raw, "en", audio_duration=19.0)
        self.assertTrue(normalized)
        self.assertTrue(all(0 <= cue.start < cue.end <= 19.0 + 1e-9 for cue in normalized))
        self.assertTrue(all("\n\n" not in cue.text for cue in normalized))
        for index, cue in enumerate(normalized):
            self.assertLessEqual(cue.end - cue.start, t.MAX_CUE_DURATION + 1e-6)
            if index:
                previous = normalized[index - 1]
                self.assertGreaterEqual(cue.start, previous.end + t.MIN_CUE_GAP - 1e-6)
            lines = cue.text.split("\n")
            self.assertLessEqual(len(lines), 2)
            self.assertTrue(all(t._visual_width(line) <= t.LATIN_LINE_WIDTH for line in lines))
        self.assertTrue(any("short" in cue.text for cue in normalized))

        short = t.normalize_segments([t.Segment(0.0, 0.2, "Hi.")], "en", 10.0)
        self.assertGreaterEqual(short[0].end - short[0].start, t.MIN_CUE_DURATION - 1e-6)

    def test_cjk_korean_and_bilingual_budgets(self) -> None:
        cjk_text = "これはとても長い日本語の字幕ですこれはとても長い日本語の字幕です"
        for cue in t.normalize_segments([t.Segment(0.0, 8.0, cjk_text)], "ja", 8.0):
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.CJK_LINE_WIDTH)

        mixed_cjk = "今日は Cohere API を使って字幕のテストをしています。これは長い文章です。"
        for cue in t.normalize_segments([t.Segment(0.0, 8.0, mixed_cjk)], "ja", 8.0):
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.CJK_LINE_WIDTH)

        korean = "안녕하세요 이것은 한국어 자막 테스트입니다 한국어는 띄어쓰기를 사용합니다"
        korean_cues = t.normalize_segments([t.Segment(0.0, 6.0, korean)], "ko", 6.0)
        self.assertEqual(" ".join(c.text for c in korean_cues).replace("\n", " "), korean)
        for cue in korean_cues:
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.CJK_LINE_WIDTH)

        english_in_ja = t.normalize_segments(
            [t.Segment(0.0, 6.0, "This is a purely English sentence that keeps the Latin budget.")],
            "ja",
            6.0,
        )
        for cue in english_in_ja:
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.LATIN_LINE_WIDTH)

    def test_awkward_widths_micro_cues_and_long_tokens(self) -> None:
        awkward = (
            "The first is that an organ is in homeostasis with the physiologic stress "
            "placed on"
        )
        awkward_cues = t.normalize_segments([t.Segment(0.0, 5.0, awkward)], "en", 5.0)
        self.assertGreaterEqual(len(awkward_cues), 2)
        for cue in awkward_cues:
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.LATIN_LINE_WIDTH)

        micro = t.normalize_segments(
            [
                t.Segment(0.0, 2.0, "The calcium can get pushed out into the blood."),
                t.Segment(2.0, 2.28, "It can get..."),
                t.Segment(2.33, 6.0, "Hidden in the endoplasmic reticulum."),
            ],
            "en",
            10.0,
        )
        self.assertEqual(len(micro), 2)
        self.assertTrue(all(cue.end - cue.start >= t.MIN_CUE_DURATION - 1e-6 for cue in micro))

        long_token = t.normalize_segments(
            [t.Segment(0.0, 5.0, "https://example.com/" + "a" * 55)],
            "en",
            5.0,
        )
        self.assertGreaterEqual(len(long_token), 2)
        for cue in long_token:
            for line in cue.text.split("\n"):
                self.assertLessEqual(t._visual_width(line), t.LATIN_LINE_WIDTH)

    def test_segments_from_text_and_writers(self) -> None:
        fallback = t.segments_from_text(
            "First sentence. Second sentence. Third sentence. Fourth sentence.",
            30.0,
            "en",
        )
        self.assertGreaterEqual(len(fallback), 3)
        self.assertEqual(fallback[0].start, 0.0)
        self.assertAlmostEqual(fallback[-1].end, 30.0)

        fallback_cjk = t.segments_from_text(
            "最初の文です。二番目の文です。三番目の文です。",
            20.0,
            "ja",
        )
        self.assertEqual(len(fallback_cjk), 3)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "out.csv")
            t.write_csv(
                [
                    t.Segment(0.0, 1.0, "今日は\nいい天気"),
                    t.Segment(1.0, 2.0, "x < 5"),
                ],
                csv_path,
            )
            with open(csv_path, encoding="utf-8") as f:
                csv_text = f.read()
            self.assertIn("今日はいい天気", csv_text)
            self.assertIn("x < 5", csv_text)

            srt_path = os.path.join(tmp, "out.srt")
            t.write_srt(
                [
                    t.Segment(0.0, 1.0, "Hello\nworld"),
                    t.Segment(1.0, 2.0, "  "),
                    t.Segment(2.0, 2.2, "Third\n\ncue"),
                ],
                srt_path,
            )
            with open(srt_path, encoding="utf-8") as f:
                srt_text = f.read()
            self.assertIn("1\n00:00:00,000 --> 00:00:01,000\nHello\nworld\n\n", srt_text)
            self.assertIn("2\n00:00:02,000 --> 00:00:02,200\nThird\ncue\n\n", srt_text)
            self.assertNotIn("\n\n\n", srt_text)

    def test_normalize_segments_fuzz_invariants(self) -> None:
        rng = random.Random(42)
        latin_words = ["hello", "world", "caption", "quick", "brown", "fox", "jumps", "video."]
        cjk_tokens = ["字幕", "テスト", "日本語", "音声", "です。", "Cohere", "API"]
        for _ in range(100):
            lang = rng.choice(["en", "ja", "ko", None])
            vocab = cjk_tokens if lang == "ja" else latin_words
            audio_duration = rng.choice([0.0, 5.0, 15.0, 30.0])
            raw: list[t.Segment] = []
            for _ in range(rng.randint(1, 8)):
                start = rng.uniform(-0.5, 25.0)
                end = start + rng.uniform(-1.0, 15.0)
                text = " ".join(rng.choices(vocab, k=rng.randint(1, 16)))
                raw.append(t.Segment(start, end, text))
            normalized = t.normalize_segments(raw, lang, audio_duration=audio_duration)
            for idx, cue in enumerate(normalized):
                self.assertGreaterEqual(cue.start, 0.0)
                self.assertGreater(cue.end, cue.start)
                self.assertLessEqual(cue.end - cue.start, t.MAX_CUE_DURATION + 1e-6)
                if audio_duration > 0:
                    self.assertLessEqual(cue.end, audio_duration + 1e-6)
                if idx > 0:
                    self.assertGreaterEqual(
                        cue.start,
                        normalized[idx - 1].end + t.MIN_CUE_GAP - 1e-6,
                    )
                self.assertLessEqual(len(cue.text.split("\n")), t.MAX_CUE_LINES)

    def test_srt_edge_cases_and_readability_fixes(self) -> None:
        # 1. Banker's rounding must never emit a zero-duration SRT cue.
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = os.path.join(tmp, "round.srt")
            t.write_srt([t.Segment(0.0015, 0.0025, "Hi.")], srt_path)
            with open(srt_path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("00:00:00,002 --> 00:00:00,003", content)

        # 2. One CJK word in an English cue must keep spaces and stay intact.
        bilingual = "In Japan, people say ありがとう to express gratitude and thanks."
        wrapped = t._wrap_text(bilingual, "en")
        self.assertIn("say ありがとう", wrapped)
        self.assertIn("ありがとう", wrapped)  # never split mid-word across lines

        # Stray CJK token in an English word list must not disable spacing globally.
        word_cues = t.words_to_segments(
            words_from_text(["Hello", "ありがとう", "world", "today."]),
            "en",
        )
        self.assertEqual(word_cues[0].text, "Hello ありがとう world today.")

        # 3. Compressed long segment with trailing silence must not trap cue 1 in 1ms.
        long_text = (
            "This is a very long sentence that clearly needs two separate subtitle cues "
            "to remain readable for viewers."
        )
        compressed = t.normalize_segments([t.Segment(5.0, 5.1, long_text)], "en", 15.0)
        self.assertGreaterEqual(len(compressed), 2)
        self.assertTrue(all(cue.end - cue.start >= t.MIN_CUE_DURATION - 1e-6 for cue in compressed))

        # 4. Sentences ending in a number must break, while standalone "1." does not.
        self.assertTrue(t._has_sentence_end("We launched in 2026."))
        self.assertFalse(t._has_sentence_end("1."))

        # 5. Short-text cues with readable duration (>= 0.85s) must not merge.
        qa = t.normalize_segments(
            [
                t.Segment(0.0, 1.5, "Are you ready?"),
                t.Segment(1.55, 3.0, "Yes."),
            ],
            "en",
            5.0,
        )
        self.assertEqual([c.text for c in qa], ["Are you ready?", "Yes."])

        # 6. Wrapping should avoid stranding determiners ("the") at end of line 1.
        det_wrapped = t._wrap_words("Yesterday we carefully walked down the long narrow road", 36)
        first_line = det_wrapped.split("\n")[0]
        self.assertFalse(first_line.endswith(" the"), det_wrapped)

        # 7. Noticeable 0.8s pause splits word-timestamp cues by default.
        paused = t.words_to_segments(
            [
                {"text": "First", "timestamp": (0.0, 0.4)},
                {"text": "part", "timestamp": (0.4, 0.8)},
                {"text": "second", "timestamp": (1.6, 2.0)},
                {"text": "part.", "timestamp": (2.0, 2.4)},
            ],
            "en",
        )
        self.assertEqual(len(paused), 2)

        # 8. Japanese uses ~5 CPS linger (longer than Korean's ~12 CPS).
        ja_cue = t.normalize_segments([t.Segment(0.0, 0.9, "これはテスト字幕です")], "ja", 10.0)[0]
        self.assertGreaterEqual(ja_cue.end - ja_cue.start, 1.8)

        # 9. _split_text_for_cues must not glue a finished sentence onto a split long sentence.
        multi = (
            "Okay. "
            "This second sentence is deliberately much longer than eighty-four characters so it must split cleanly."
        )
        split_parts = t._split_text_for_cues(multi, "en")
        self.assertEqual(split_parts[0], "Okay.")

        # 10. _sentence_units with language=None must keep spaces around lone CJK words.
        units = t._sentence_units("In Japan, people say ありがとう. Next sentence.")
        self.assertEqual(units, ["In Japan, people say ありがとう.", "Next sentence."])

        # 11. words_to_segments backtracks to comma / escapes trailing determiners on overflow.
        clause_words = words_from_text(
            [
                "Now", "that", "we've", "completed", "our", "discussion", "of",
                "leukemias,", "we", "can", "now", "address", "lymph", "nodes.",
            ],
            step=0.25,
        )
        clause_cues = t.words_to_segments(clause_words, "en")
        self.assertEqual(
            [c.text for c in clause_cues],
            [
                "Now that we've completed our discussion of leukemias,",
                "we can now address lymph nodes.",
            ],
        )
        self.assertAlmostEqual(clause_cues[1].start, clause_words[8]["timestamp"][0])

        no_comma_words = words_from_text(
            [
                "Yesterday", "we", "carefully", "walked", "all", "around", "the",
                "neighborhood", "looking", "at", "the", "bright", "stars", "tonight.",
            ],
            step=0.25,
        )
        no_comma_cues = t.words_to_segments(no_comma_words, "en")
        self.assertGreaterEqual(len(no_comma_cues), 2)
        self.assertFalse(no_comma_cues[0].text.endswith(" the"))

        # 12. Larger pause right before incoming word beats smaller earlier pause.
        pause_words = [
            {"text": "Alpha", "timestamp": (0.0, 0.2)},
            {"text": "beta", "timestamp": (0.2, 0.4)},
            {"text": "gamma", "timestamp": (0.4, 0.6)},
            {"text": "delta", "timestamp": (0.6, 0.8)},
            {"text": "epsilon", "timestamp": (1.02, 1.2)},   # 0.22s pause before epsilon
            {"text": "zeta", "timestamp": (1.2, 1.4)},
            {"text": "eta", "timestamp": (1.4, 1.6)},
            {"text": "theta", "timestamp": (1.6, 1.8)},
            {"text": "iota", "timestamp": (1.8, 2.0)},
            {"text": "kappa", "timestamp": (2.0, 2.2)},
            {"text": "lambda", "timestamp": (2.2, 2.4)},
            {"text": "mu", "timestamp": (2.4, 2.6)},
            {"text": "nu", "timestamp": (2.6, 2.8)},
            {"text": "xi", "timestamp": (2.8, 3.0)},
            {"text": "omicron", "timestamp": (3.45, 3.65)},  # 0.45s pause right at overflow
            {"text": "pi.", "timestamp": (3.65, 3.85)},
        ]
        pause_cues = t.words_to_segments(pause_words, "en")
        self.assertTrue(pause_cues[0].text.endswith("xi"), pause_cues)


if __name__ == "__main__":
    unittest.main()
