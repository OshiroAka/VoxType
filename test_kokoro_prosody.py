#!/usr/bin/env python3
"""Focused regression tests for VoxType's original Japanese voice prosody."""

from __future__ import annotations

import math
import unittest

import numpy as np

from kokoro_daemon import (
    apply_speed_contour,
    apply_terminal_contour,
    find_breath_cuts,
    normalize_prosody_text,
    split_prosody_segments,
    terminal_mark,
)


class TextProsodyTests(unittest.TestCase):
    def test_normalizes_layout_without_losing_punctuation(self) -> None:
        self.assertEqual(
            normalize_prosody_text("  Espera...  \r\n  sério?!  "),
            "Espera...\nsério?!",
        )

    def test_splits_expressive_boundaries_and_preserves_quotes(self) -> None:
        self.assertEqual(
            split_prosody_segments('Você fez isso? "Fiz!"\nAgora acabou.'),
            [
                ("Você fez isso?", "?", 190, 0.93),
                ('"Fiz!"', "!", 155, 1.06),
                ("Agora acabou.", "", 190, 0.92),
            ],
        )

    def test_ellipsis_gets_a_longer_pause(self) -> None:
        self.assertEqual(
            split_prosody_segments("Espera... não faz isso!"),
            [
                ("Espera...", "", 310, 0.86),
                ("não faz isso!", "!", 155, 1.06),
            ],
        )

    def test_comma_colon_and_period_create_distinct_cadence(self) -> None:
        self.assertEqual(
            split_prosody_segments("Olha, são 3,50: acabou."),
            [
                ("Olha,", "", 90, 1.04),
                ("são 3,50:", "", 120, 0.96),
                ("acabou.", "", 190, 0.92),
            ],
        )

    def test_abbreviation_does_not_break_the_sentence(self) -> None:
        self.assertEqual(
            split_prosody_segments("O Dr. João chegou."),
            [("O Dr. João chegou.", "", 190, 0.92)],
        )

    def test_long_unpunctuated_text_gets_a_breath_group(self) -> None:
        segments = split_prosody_segments(
            "eu estava pensando nisso desde ontem e não sabia como explicar mas agora ficou bem mais fácil de entender"
        )
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][2:], (75, 1.03))
        self.assertEqual(segments[1][2:], (0, 1.0))

    def test_terminal_mark_accepts_closing_quotes(self) -> None:
        self.assertEqual(terminal_mark('"Sério?"'), "?")
        self.assertEqual(terminal_mark("Tudo bem."), "")


class AudioProsodyTests(unittest.TestCase):
    def test_question_contour_keeps_exact_sample_count(self) -> None:
        sample_rate = 24_000
        duration = 0.9
        time = np.arange(round(sample_rate * duration)) / sample_rate
        envelope = np.minimum(1.0, time / 0.04) * np.minimum(
            1.0, (duration - time) / 0.04
        )
        source = (0.18 * np.sin(2.0 * math.pi * 220.0 * time) * envelope).astype(
            np.float32
        )
        result = np.asarray(
            apply_terminal_contour(source, sample_rate, "?"), dtype=np.float32
        )
        self.assertEqual(result.shape, source.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(np.mean(np.abs(result - source))), 0.001)

    def test_unmarked_audio_is_untouched(self) -> None:
        source = np.linspace(-0.1, 0.1, 24_000, dtype=np.float32)
        self.assertIs(apply_terminal_contour(source, 24_000, ""), source)

    def test_finds_a_quiet_breath_boundary(self) -> None:
        sample_rate = 24_000
        source = np.full(sample_rate * 2, 0.1, dtype=np.float32)
        source[sample_rate - 300 : sample_rate + 300] = 0.0
        segments = [
            ("primeiro trecho,", "", 90, 1.02),
            ("segundo trecho.", "", 190, 0.95),
        ]
        cuts = find_breath_cuts(source, sample_rate, segments)
        self.assertEqual(len(cuts), 1)
        self.assertLess(abs(cuts[0] - sample_rate), 400)

    def test_slow_final_cadence_increases_duration(self) -> None:
        sample_rate = 24_000
        time = np.arange(sample_rate) / sample_rate
        source = (0.15 * np.sin(2.0 * math.pi * 220.0 * time)).astype(np.float32)
        result = np.asarray(apply_speed_contour(source, sample_rate, 0.95))
        self.assertGreater(result.size, source.size)


if __name__ == "__main__":
    unittest.main()
