"""Tests for meaning {...} blocks, manual subrange mode, LLM substitution, and incremental range cache."""
import unittest

from aligned_song_video_runner import (
    block_has_lyric_text,
    clean_lyrics_for_alignment_text,
    format_range_meaning,
    is_alignment_meta_token,
    parse_lyrics_txt,
)


class MeaningParsingTests(unittest.TestCase):
    def test_single_subrange_meaning_and_meta(self):
        text = """
[Verse 1]
{Hero walks through heavy rain under neon signs.}
First sung line
Second sung line
"""
        blocks = parse_lyrics_txt(text)
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertTrue(block["has_meaning"])
        self.assertEqual(block["bracket_directives"], ["Verse 1"])
        self.assertEqual(block["lines_text"], ["First sung line", "Second sung line"])
        self.assertEqual(block["subrange_meanings"], ["Hero walks through heavy rain under neon signs."])
        self.assertEqual(block["meaning"], "Hero walks through heavy rain under neon signs.")
        self.assertEqual(block["subrange_dividers"], [])

    def test_multiple_subranges_and_multiline_and_accumulated_meaning(self):
        text = """
[Verse 2]
{Opening beat.}
Line one
{
Additional detail
across lines
}
Line two
---
[Still range meta]
{Second beat after divider.}
Line three
Line four
"""
        blocks = parse_lyrics_txt(text)
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertTrue(block["has_meaning"])
        self.assertEqual(block["bracket_directives"], ["Verse 2", "Still range meta"])
        self.assertEqual(block["lines_text"], ["Line one", "Line two", "Line three", "Line four"])
        self.assertEqual(block["subrange_dividers"], [{"kind": "after_line", "after_line": 2}])
        self.assertEqual(
            block["subrange_meanings"],
            [
                "Opening beat.\nAdditional detail\nacross lines",
                "Second beat after divider.",
            ],
        )
        self.assertEqual(
            block["meaning"],
            format_range_meaning(block["subrange_meanings"]),
        )
        self.assertIn("Part 1/2: Opening beat.", block["meaning"])
        self.assertIn("Part 2/2: Second beat after divider.", block["meaning"])

    def test_nonlyrical_block_with_meaning_stays_nonlyrical(self):
        text = """
[Instrumental]
{Camera rises over the empty bridge as snow covers the tracks.}
***
[Verse]
Sung line
"""
        blocks = parse_lyrics_txt(text)
        self.assertEqual(len(blocks), 2)
        self.assertFalse(block_has_lyric_text(blocks[0]))
        self.assertTrue(blocks[0]["has_meaning"])
        self.assertEqual(
            blocks[0]["subrange_meanings"],
            ["Camera rises over the empty bridge as snow covers the tracks."],
        )
        self.assertTrue(block_has_lyric_text(blocks[1]))
        self.assertFalse(blocks[1]["has_meaning"])
        self.assertEqual(blocks[1]["meaning"], "")

    def test_clean_alignment_and_meta_tokens_exclude_meaning(self):
        text = """
[Intro]
{Atmosphere description.}
***
[Verse 1]
{First beat.}
Hello world
{
Multiline beat
line two
}
Second line
---
{Second beat.}
Third line
"""
        clean = clean_lyrics_for_alignment_text(text)
        self.assertEqual(clean, "Hello world\nSecond line\nThird line\n")
        self.assertTrue(is_alignment_meta_token("{meaning}"))
        self.assertTrue(is_alignment_meta_token("{open"))
        self.assertTrue(is_alignment_meta_token("close}"))
        self.assertFalse(is_alignment_meta_token("Hello"))

    def test_missing_meaning_in_one_subrange_raises(self):
        text = """
{First beat.}
Line one
---
Line two
"""
        with self.assertRaisesRegex(RuntimeError, r"subrange slot\(s\): 1"):
            parse_lyrics_txt(text)

    def test_untimed_divider_without_lyric_groups_in_meaning_block_raises(self):
        text = """
[Instrumental]
{First beat.}
---
{Second beat.}
"""
        with self.assertRaisesRegex(RuntimeError, "untimed '---' divider"):
            parse_lyrics_txt(text)

    def test_empty_and_unclosed_meaning_blocks_raise(self):
        with self.assertRaisesRegex(RuntimeError, "Empty meaning block"):
            parse_lyrics_txt("{}\nLine one\n")
        with self.assertRaisesRegex(RuntimeError, "Unclosed meaning block"):
            parse_lyrics_txt("{Unclosed\nLine one\n")
        with self.assertRaisesRegex(RuntimeError, "Unclosed meaning block"):
            parse_lyrics_txt("{Unclosed\n---\n{Second}\n")
        with self.assertRaisesRegex(RuntimeError, "Unclosed meaning block"):
            clean_lyrics_for_alignment_text("{Unclosed\nLine one\n")
        with self.assertRaisesRegex(RuntimeError, "Unexpected closing '}'"):
            parse_lyrics_txt("Stray closing}\n")

    def test_blocks_without_meaning_keep_existing_behavior(self):
        text = """
[Verse]
Line one
---
Line two
Line three
"""
        blocks = parse_lyrics_txt(text)
        self.assertEqual(len(blocks), 1)
        self.assertFalse(blocks[0]["has_meaning"])
        self.assertEqual(blocks[0]["subrange_meanings"], [])
        self.assertEqual(blocks[0]["meaning"], "")
        self.assertEqual(blocks[0]["subrange_divider_after_lines"], [1])


if __name__ == "__main__":
    unittest.main()
