"""Testy přiřazení mluvčích k finálnímu přepisu (bez pyannote)."""

import unittest

from diarization import build_speaker_turns, relabel_speakers, speaker_for_interval


def _w(word, start, end):
    return {"word": word, "start": start, "end": end}


def _asr(words):
    return {"transcriptions": [{"source": {"engine": "parakeet-tdt"}, "segments": [{"start": 0.0, "end": 99.0, "words": words}]}]}


TURNS = [
    {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
    {"start": 2.2, "end": 5.0, "speaker": "SPEAKER_01"},
]


class SpeakerForIntervalTest(unittest.TestCase):
    def test_largest_overlap(self):
        self.assertEqual(speaker_for_interval(1.8, 2.6, TURNS), "SPEAKER_01")

    def test_nearest_turn_without_overlap(self):
        self.assertEqual(speaker_for_interval(2.12, 2.18, TURNS), "SPEAKER_01")

    def test_no_turns(self):
        self.assertIsNone(speaker_for_interval(0.0, 1.0, []))


class RelabelTest(unittest.TestCase):
    def test_order_of_first_appearance(self):
        turns = [{"start": 0, "end": 1, "speaker": "SPEAKER_03"}, {"start": 1, "end": 2, "speaker": "SPEAKER_00"}]
        self.assertEqual([t["speaker"] for t in relabel_speakers(turns)], ["SPEAKER_00", "SPEAKER_01"])

    def test_unknown_is_kept(self):
        turns = [{"start": 0, "end": 1, "speaker": "UNKNOWN"}, {"start": 1, "end": 2, "speaker": "SPEAKER_01"}]
        self.assertEqual([t["speaker"] for t in relabel_speakers(turns)], ["UNKNOWN", "SPEAKER_00"])


class BuildSpeakerTurnsTest(unittest.TestCase):
    def test_splits_segment_at_speaker_change(self):
        words = [_w("Dobrý", 0.1, 0.5), _w("den.", 0.5, 0.9), _w("Dobrý", 2.3, 2.7), _w("den,", 2.7, 3.0), _w("prosím.", 3.0, 3.5)]
        final = [{"id": 1, "start": 0.0, "end": 4.0, "text": "Dobrý den. Dobrý den, prosím."}]
        turns = build_speaker_turns(final, _asr(words), TURNS)
        self.assertEqual([(t["speaker"], t["text"]) for t in turns],
                         [("SPEAKER_00", "Dobrý den."), ("SPEAKER_01", "Dobrý den, prosím.")])
        self.assertEqual((turns[1]["start"], turns[1]["end"]), (2.3, 3.5))

    def test_llm_changed_and_inserted_words_follow_neighbours(self):
        words = [_w("volám", 0.1, 0.5), _w("ze", 0.5, 0.6), _w("stárnetu", 0.6, 1.2), _w("ano", 2.5, 2.9)]
        final = [{"id": 1, "start": 0.0, "end": 4.0, "text": "Volám vám ze Starnetu. Ano."}]
        turns = build_speaker_turns(final, _asr(words), TURNS)
        self.assertEqual([(t["speaker"], t["text"]) for t in turns],
                         [("SPEAKER_00", "Volám vám ze Starnetu."), ("SPEAKER_01", "Ano.")])

    def test_same_speaker_merges_across_segments(self):
        words = [_w("ano", 2.3, 2.6), _w("jasně", 3.5, 3.9)]
        final = [{"id": 1, "start": 2.2, "end": 3.0, "text": "Ano."}, {"id": 2, "start": 3.4, "end": 4.0, "text": "Jasně."}]
        turns = build_speaker_turns(final, _asr(words), TURNS)
        # jediný mluvčí výstupu je po přečíslování SPEAKER_00
        self.assertEqual([(t["speaker"], t["text"]) for t in turns], [("SPEAKER_00", "Ano. Jasně.")])

    def test_segment_without_reference_words_uses_dominant_speaker(self):
        final = [{"id": 1, "start": 2.2, "end": 4.0, "text": "Děkuji."}]
        turns = build_speaker_turns(final, _asr([]), TURNS)
        self.assertEqual([(t["speaker"], t["text"]) for t in turns], [("SPEAKER_00", "Děkuji.")])

    def test_without_diarization_turns(self):
        final = [{"id": 1, "start": 0.0, "end": 1.0, "text": "Haló."}]
        self.assertEqual(build_speaker_turns(final, _asr([]), [])[0]["speaker"], "UNKNOWN")


class RelabelOutputTest(unittest.TestCase):
    def test_first_turn_without_words_does_not_shift_labels(self):
        # Pyannote: SPEAKER_00 mluví jen na začátku bez přepsaných slov.
        turns = [
            {"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 3.0, "speaker": "SPEAKER_01"},
            {"start": 3.2, "end": 5.0, "speaker": "SPEAKER_00"},
        ]
        asr = _asr([_w("Dobrý", 1.0, 1.4), _w("den", 1.5, 1.8), _w("ano", 3.3, 3.6)])
        result = build_speaker_turns([{"start": 0.0, "end": 5.0, "text": "Dobrý den ano"}], asr, turns)
        self.assertEqual([t["speaker"] for t in result], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual([t["text"] for t in result], ["Dobrý den", "ano"])


if __name__ == "__main__":
    unittest.main()
