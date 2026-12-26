"""Testy spojování sousedních VAD úseků do delších celků."""

import unittest

from audio_segmentation import merge_speech_timestamps

SR = 16_000


def _ts(*pairs):
    return [{"start": int(start * SR), "end": int(end * SR)} for start, end in pairs]


def _sec(timestamps):
    return [(item["start"] / SR, item["end"] / SR) for item in timestamps]


def _merge(*pairs):
    return _sec(merge_speech_timestamps(_ts(*pairs), SR, max_seconds=29.0, max_gap_seconds=2.0))


class MergeSpeechTimestampsTest(unittest.TestCase):
    def test_merges_up_to_max_seconds(self):
        self.assertEqual(_merge((0, 10), (10.5, 20), (21, 28), (28.5, 35)), [(0, 28), (28.5, 35)])

    def test_does_not_merge_over_long_pause(self):
        self.assertEqual(_merge((0, 5), (7.5, 12)), [(0, 5), (7.5, 12)])

    def test_short_remainder_joins_neighbour_over_limit(self):
        self.assertEqual(_merge((0, 28.8), (29, 29.5)), [(0, 29.5)])

    def test_short_chunk_joins_closer_neighbour(self):
        self.assertEqual(_merge((0, 28), (28.5, 29.2), (31, 59)), [(0, 29.2), (31, 59)])

    def test_isolated_short_chunk_stays(self):
        self.assertEqual(_merge((0, 0.6), (4, 10)), [(0, 0.6), (4, 10)])

    def test_short_chunk_joins_over_longer_pause_when_allowed(self):
        merged = merge_speech_timestamps(
            _ts((0, 20), (24, 26), (40, 50)),
            SR,
            max_seconds=29.0,
            max_gap_seconds=2.0,
            min_seconds=5.0,
            short_max_gap_seconds=5.0,
        )
        self.assertEqual(_sec(merged), [(0, 26), (40, 50)])

    def test_short_chunk_stays_after_very_long_pause(self):
        merged = merge_speech_timestamps(
            _ts((0, 20), (30, 32), (40, 50)),
            SR,
            max_seconds=29.0,
            max_gap_seconds=2.0,
            min_seconds=5.0,
            short_max_gap_seconds=5.0,
        )
        self.assertEqual(_sec(merged), [(0, 20), (30, 32), (40, 50)])

    def test_long_single_chunk_is_not_split(self):
        self.assertEqual(_merge((0, 40)), [(0, 40)])


if __name__ == "__main__":
    unittest.main()
