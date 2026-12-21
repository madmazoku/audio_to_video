"""Tests for meaning {...} blocks, manual subrange mode, LLM substitution, and incremental range cache."""
import unittest

from aligned_song_video_runner import (
    block_has_lyric_text,
    build_song_context_prompt,
    build_subrange_instruction,
    build_subranges_for_block,
    clean_lyrics_for_alignment_text,
    cleanup_block_plan_parts,
    coalesce_short_nonlyrical_blocks,
    format_range_meaning,
    format_verse_context,
    is_alignment_meta_token,
    parse_lyrics_txt,
    range_generation_fingerprint,
    sync_cached_verses_with_lyrics,
    validate_meaning_block_subranges,
    write_range_debug_files,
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


def _make_timed_meaning_block(start, end, lines, subrange_dividers, subrange_meanings, block_index=0):
    has_meaning = bool(subrange_meanings)
    verse = {
        "index": block_index + 1,
        "start": start,
        "end": end,
        "duration": end - start,
        "text": "\n".join(ln["text"] for ln in lines),
        "lines": lines,
        "bracket_directives": ["Verse"],
        "subrange_divider_after_lines": [d["after_line"] for d in subrange_dividers if d.get("kind") == "after_line"],
        "timed_subrange_boundaries": [d for d in subrange_dividers if d.get("kind") == "timed"],
        "subrange_dividers": subrange_dividers,
        "has_meaning": has_meaning,
        "subrange_meanings": subrange_meanings,
        "meaning": format_range_meaning(subrange_meanings) if has_meaning else "",
    }
    return {
        "block_index": block_index,
        "kind": "verse" if lines else "instrumental",
        "start": start,
        "end": end,
        "duration": end - start,
        "text": verse["text"],
        "verse": verse,
        "bracket_directives": ["Verse"],
        "subrange_divider_after_lines": list(verse["subrange_divider_after_lines"]),
        "timed_subrange_boundaries": list(verse["timed_subrange_boundaries"]),
        "subrange_dividers": list(subrange_dividers),
        "has_meaning": has_meaning,
        "subrange_meanings": list(subrange_meanings),
        "meaning": verse["meaning"],
    }


class ManualSubrangeValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "min_workflow_seconds": 2.0,
            "recommended_workflow_seconds": 6.0,
            "max_workflow_seconds": 10.0,
            "manual_boundary_snap_max_seconds": 2.0,
        }

    def test_single_subrange_meaning_block(self):
        lines = [
            {"index": 1, "text": "a", "start": 0.0, "end": 4.0, "words": [{"text": "a", "start": 0.0, "end": 4.0}]},
            {"index": 2, "text": "b", "start": 4.0, "end": 8.0, "words": [{"text": "b", "start": 4.0, "end": 8.0}]},
        ]
        block = _make_timed_meaning_block(0.0, 8.0, lines, [], ["Whole beat"])
        subranges = build_subranges_for_block(block, self.config)
        self.assertEqual(len(subranges), 1)
        self.assertTrue(subranges[0]["has_meaning"])
        self.assertEqual(subranges[0]["meaning"], "Whole beat")
        self.assertEqual(subranges[0]["text_mode"], "whole_range")

    def test_multiple_subranges_with_manual_line_dividers(self):
        lines = [
            {"index": 1, "text": "one", "start": 0.0, "end": 4.0, "words": [{"text": "one", "start": 0.0, "end": 4.0}]},
            {"index": 2, "text": "two", "start": 4.0, "end": 8.0, "words": [{"text": "two", "start": 4.0, "end": 8.0}]},
            {"index": 3, "text": "three", "start": 8.0, "end": 12.0, "words": [{"text": "three", "start": 8.0, "end": 12.0}]},
            {"index": 4, "text": "four", "start": 12.0, "end": 17.0, "words": [{"text": "four", "start": 12.0, "end": 17.0}]},
        ]
        dividers = [
            {"kind": "after_line", "after_line": 1},
            {"kind": "after_line", "after_line": 2},
        ]
        block = _make_timed_meaning_block(0.0, 17.0, lines, dividers, ["Beat 1", "Beat 2", "Beat 3"])
        subranges = build_subranges_for_block(block, self.config)
        self.assertEqual(len(subranges), 3)
        self.assertEqual([s["meaning"] for s in subranges], ["Beat 1", "Beat 2", "Beat 3"])
        self.assertEqual([round(s["duration"], 2) for s in subranges], [4.0, 4.0, 9.0])

    def test_meaning_block_rejects_oversized_and_undersized_subranges(self):
        lines = [
            {"index": 1, "text": "a", "start": 0.0, "end": 12.0, "words": [{"text": "a", "start": 0.0, "end": 12.0}]},
        ]
        too_long = _make_timed_meaning_block(0.0, 12.0, lines, [], ["Too long"])
        with self.assertRaisesRegex(RuntimeError, "above max_workflow_seconds"):
            validate_meaning_block_subranges([too_long], self.config)

        lines_short = [
            {"index": 1, "text": "a", "start": 0.0, "end": 1.0, "words": [{"text": "a", "start": 0.0, "end": 1.0}]},
            {"index": 2, "text": "b", "start": 1.0, "end": 6.0, "words": [{"text": "b", "start": 1.0, "end": 6.0}]},
        ]
        too_short = _make_timed_meaning_block(
            0.0, 6.0, lines_short, [{"kind": "after_line", "after_line": 1}], ["Short", "Long"]
        )
        with self.assertRaisesRegex(RuntimeError, "below min_workflow_seconds"):
            validate_meaning_block_subranges([too_short], self.config)

    def test_short_nonlyrical_meaning_block_refuses_coalesce(self):
        block = _make_timed_meaning_block(0.0, 1.0, [], [], ["Too short instrumental"], block_index=0)
        with self.assertRaisesRegex(RuntimeError, "Automatic folding into an adjacent range is disabled"):
            coalesce_short_nonlyrical_blocks([block], self.config)


class LlmMeaningSubstitutionTests(unittest.TestCase):
    def test_song_context_and_local_context_substitute_meaning(self):
        meaning_verse = {
            "index": 1,
            "text": "Оригинальная строка",
            "has_meaning": True,
            "subrange_meanings": ["A hero steps onto a snowy bridge."],
            "meaning": "A hero steps onto a snowy bridge.",
            "bracket_directives": ["Verse 1"],
        }
        plain_verse = {
            "index": 2,
            "text": "English chorus line",
            "has_meaning": False,
            "subrange_meanings": [],
            "meaning": "",
            "bracket_directives": ["Chorus"],
        }
        rules = {"song_context_user.txt": "STYLE={{VIDEO_STYLE}}\nBODY={{ALL_LYRICS}}"}
        prompt = build_song_context_prompt(rules, "anime", [meaning_verse, plain_verse])
        self.assertIn("A hero steps onto a snowy bridge.", prompt)
        self.assertNotIn("Оригинальная строка", prompt)
        self.assertIn("English chorus line", prompt)

        ctx_meaning = format_verse_context(meaning_verse, "CURRENT VERSE")
        self.assertIn("Meaning:\nA hero steps onto a snowy bridge.", ctx_meaning)
        self.assertNotIn("Оригинальная строка", ctx_meaning)
        self.assertNotIn("Lyrics:", ctx_meaning)

        ctx_plain = format_verse_context(plain_verse, "previous/next context")
        self.assertIn("Lyrics:\nEnglish chorus line", ctx_plain)

    def test_subrange_instruction_uses_meaning_for_single_and_multi_subrange(self):
        lines = [
            {"index": 1, "text": "Оригинал 1", "start": 0.0, "end": 4.0, "words": [{"text": "Оригинал 1", "start": 0.0, "end": 4.0}]},
            {"index": 2, "text": "Оригинал 2", "start": 4.0, "end": 8.0, "words": [{"text": "Оригинал 2", "start": 4.0, "end": 8.0}]},
        ]
        config = {
            "min_workflow_seconds": 2.0,
            "recommended_workflow_seconds": 6.0,
            "max_workflow_seconds": 10.0,
            "manual_boundary_snap_max_seconds": 2.0,
        }
        single_block = _make_timed_meaning_block(0.0, 8.0, lines, [], ["Whole scene in English."])
        single_subs = build_subranges_for_block(single_block, config)
        single_prompt = build_subrange_instruction(single_block, single_subs[0], 0, 1)
        self.assertIn("FULL SEMANTIC RANGE MEANING:\nWhole scene in English.", single_prompt)
        self.assertNotIn("Оригинал 1", single_prompt)
        self.assertNotIn("CURRENT SUBRANGE MEANING", single_prompt)

        multi_block = _make_timed_meaning_block(
            0.0,
            8.0,
            lines,
            [{"kind": "after_line", "after_line": 1}],
            ["First beat in English.", "Second beat in English."],
        )
        multi_subs = build_subranges_for_block(multi_block, config)
        multi_prompt = build_subrange_instruction(multi_block, multi_subs[1], 1, 2)
        self.assertIn("FULL SEMANTIC RANGE MEANING:", multi_prompt)
        self.assertIn("CURRENT SUBRANGE MEANING", multi_prompt)
        self.assertIn("Second beat in English.", multi_prompt)
        self.assertNotIn("Оригинал 1", multi_prompt)
        self.assertNotIn("Оригинал 2", multi_prompt)

    def test_write_range_debug_files_writes_meaning_artifacts(self):
        import json
        import tempfile
        from pathlib import Path

        lines = [
            {"index": 1, "text": "Orig 1", "start": 0.0, "end": 4.0, "words": [{"text": "Orig 1", "start": 0.0, "end": 4.0}]},
        ]
        block = _make_timed_meaning_block(0.0, 4.0, lines, [], ["Debug meaning text."], block_index=3)
        subranges = [{
            "block_index": 3,
            "kind": "verse",
            "start": 0.0,
            "end": 4.0,
            "duration": 4.0,
            "text": "Orig 1",
            "text_mode": "whole_range",
            "has_meaning": True,
            "meaning": "Debug meaning text.",
        }]
        with tempfile.TemporaryDirectory() as tmp:
            debug_dir = Path(tmp)
            rdir = write_range_debug_files(block, subranges, debug_dir)
            self.assertEqual((rdir / "range_meaning.txt").read_text(encoding="utf-8"), "Debug meaning text.")
            self.assertEqual((rdir / "part_000" / "subrange_meaning.txt").read_text(encoding="utf-8"), "Debug meaning text.")
            rc = json.loads((rdir / "range_context.json").read_text(encoding="utf-8"))
            self.assertTrue(rc["has_meaning"])
            self.assertEqual(rc["meaning"], "Debug meaning text.")


class IncrementalRangeCacheTests(unittest.TestCase):
    def _make_cached_verse(self, index, start, end, lines_text, directives=None, dividers=None):
        lines = []
        cursor = start
        step = (end - start) / max(1, len(lines_text))
        for li, text in enumerate(lines_text, 1):
            lines.append({"index": li, "text": text, "start": cursor, "end": cursor + step, "words": []})
            cursor += step
        return {
            "index": index,
            "start": start,
            "end": end,
            "duration": end - start,
            "text": "\n".join(lines_text),
            "lines": lines,
            "bracket_directives": list(directives or []),
            "subrange_divider_after_lines": list(dividers or []),
            "timed_subrange_boundaries": [],
            "subrange_dividers": [{"kind": "after_line", "after_line": d} for d in (dividers or [])],
            "has_meaning": False,
            "subrange_meanings": [],
            "meaning": "",
            "semantic_boundary_before": None,
        }

    def test_sync_updates_only_changed_range_and_preserves_all_timings(self):
        cached = [
            self._make_cached_verse(1, 0.0, 10.0, ["First A", "First B"], ["Verse 1"]),
            self._make_cached_verse(2, 10.0, 22.0, ["Second A", "Second B", "Second C"], ["Verse 2"], [1]),
        ]
        updated_lyrics = """
[Verse 1]
First A
First B
***
[Verse 2]
{Beat 1}
Second A
---
{Beat 2}
Second B
---
{Beat 3}
Second C
"""
        lyrics_verses = parse_lyrics_txt(updated_lyrics)
        synced, updated = sync_cached_verses_with_lyrics(cached, lyrics_verses)
        self.assertEqual(updated, [1])
        self.assertEqual((synced[0]["start"], synced[0]["end"], synced[0]["duration"]), (0.0, 10.0, 10.0))
        self.assertEqual((synced[1]["start"], synced[1]["end"], synced[1]["duration"]), (10.0, 22.0, 12.0))
        self.assertFalse(synced[0]["has_meaning"])
        self.assertTrue(synced[1]["has_meaning"])
        self.assertEqual(synced[1]["subrange_meanings"], ["Beat 1", "Beat 2", "Beat 3"])
        self.assertEqual(synced[1]["subrange_divider_after_lines"], [1, 2])

    def test_sync_rejects_sung_text_and_range_count_changes(self):
        cached = [self._make_cached_verse(1, 0.0, 10.0, ["Original line"])]
        with self.assertRaisesRegex(RuntimeError, "Sung lyric lines changed in R000"):
            sync_cached_verses_with_lyrics(cached, parse_lyrics_txt("Edited line\n"))
        with self.assertRaisesRegex(RuntimeError, "range count"):
            sync_cached_verses_with_lyrics(cached, parse_lyrics_txt("Original line\n***\nExtra\n"))

    def test_cleanup_block_plan_parts_removes_only_target_block_parts(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            plans = Path(tmp)
            keep_agg = plans / "plan_004.json"
            keep_other = plans / "plan_005_part_000.json"
            drop_a = plans / "plan_004_part_002.json"
            drop_b = plans / "plan_004_part_002_request.txt"
            for p in (keep_agg, keep_other, drop_a, drop_b):
                p.write_text("{}", encoding="utf-8")
            cleanup_block_plan_parts(plans, 4)
            self.assertTrue(keep_agg.exists())
            self.assertTrue(keep_other.exists())
            self.assertFalse(drop_a.exists())
            self.assertFalse(drop_b.exists())

    def test_range_generation_fingerprint_changes_on_meaning_or_split_change(self):
        block = _make_timed_meaning_block(0.0, 8.0, [], [], ["Scene A"])
        subs_a = [{"start": 0.0, "end": 8.0, "meaning": "Scene A"}]
        fp_a = range_generation_fingerprint(block, subs_a, "anime")
        subs_b = [{"start": 0.0, "end": 8.0, "meaning": "Scene B"}]
        block_b = _make_timed_meaning_block(0.0, 8.0, [], [], ["Scene B"])
        fp_b = range_generation_fingerprint(block_b, subs_b, "anime")
        self.assertNotEqual(fp_a["semantic_hash"], fp_b["semantic_hash"])
        subs_split = [
            {"start": 0.0, "end": 4.0, "meaning": "Scene A"},
            {"start": 4.0, "end": 8.0, "meaning": "Scene A2"},
        ]
        fp_split = range_generation_fingerprint(block, subs_split, "anime")
        self.assertNotEqual(fp_a["subrange_count"], fp_split["subrange_count"])


if __name__ == "__main__":
    unittest.main()
