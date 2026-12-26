"""Testy kontrol výstupu diarizace (bez API)."""

import unittest

from checks import evaluate, parse_lines, strip_labels


def _turn(speaker, start, end, text):
    return {"speaker": speaker, "start": start, "end": end, "text": text}


TURNS = [
    _turn("SPEAKER_00", 0.5, 3.0, "Dobrý den, technická podpora."),
    _turn("SPEAKER_01", 3.2, 8.0, "Dobrý den, nejde mi internet od rána."),
    _turn("SPEAKER_00", 8.3, 12.0, "Dobře, podívám se na to."),
]


def _text(turns):
    return "\n".join(f"[{t['speaker']}] {t['text']}" for t in turns)


class EvaluateTest(unittest.TestCase):
    def test_valid_output_passes(self):
        result = evaluate(_text(TURNS), TURNS, 12.5, 2)
        self.assertTrue(result["passed"], result["checks"])
        self.assertEqual(result["stats"]["num_speakers"], 2)
        self.assertEqual(result["flags"], [])

    def test_missing_turns(self):
        result = evaluate(_text(TURNS), None, 12.5, 2)
        self.assertFalse(result["checks"]["has_speaker_turns"])

    def test_text_and_turns_differ(self):
        turns = [dict(t) for t in TURNS]
        turns[1]["text"] = "Dobrý den."
        self.assertFalse(evaluate(_text(TURNS), turns, 12.5, 2)["checks"]["lines_match_turns"])

    def test_invalid_line_format(self):
        result = evaluate(_text(TURNS) + "\nbez značky", TURNS, 12.5, 2)
        self.assertFalse(result["checks"]["format_lines"])

    def test_too_many_speakers(self):
        turns = TURNS + [_turn("SPEAKER_02", 12.1, 13.0, "Haló?")]
        result = evaluate(_text(turns), turns, 13.5, 2)
        self.assertFalse(result["checks"]["speaker_count_ok"])
        self.assertTrue(evaluate(_text(turns), turns, 13.5, 0)["checks"]["speaker_count_ok"])

    def test_labels_not_in_first_appearance_order(self):
        turns = [dict(t, speaker={"SPEAKER_00": "SPEAKER_01", "SPEAKER_01": "SPEAKER_00"}[t["speaker"]]) for t in TURNS]
        self.assertFalse(evaluate(_text(turns), turns, 12.5, 2)["checks"]["labels_sequential"])

    def test_adjacent_same_speaker(self):
        turns = [TURNS[0], dict(TURNS[1], speaker="SPEAKER_00")]
        self.assertFalse(evaluate(_text(turns), turns, 12.5, 2)["checks"]["adjacent_speakers_differ"])

    def test_times(self):
        turns = [TURNS[1], TURNS[0]]  # nesetříděné
        self.assertFalse(evaluate(_text(turns), turns, 12.5, 2)["checks"]["times_valid"])
        self.assertFalse(evaluate(_text(TURNS), TURNS, 10.0, 2)["checks"]["times_valid"])

    def test_flags(self):
        single = [_turn("SPEAKER_00", 0.0, 5.0, "Jen jeden mluvčí.")]
        self.assertIn("single_speaker", evaluate(_text(single), single, 5.0, 2)["flags"])
        minor = [_turn("SPEAKER_00", 0.0, 50.0, "slovo " * 40), _turn("SPEAKER_01", 50.5, 51.0, "mhm")]
        self.assertIn("minor_speaker_share", evaluate(_text(minor), minor, 52.0, 2)["flags"])
        self.assertIn("long_turn", evaluate(_text(TURNS), TURNS, 12.5, 2, thresholds={"long_turn_sec": 3.0})["flags"])

    def test_plain_similarity(self):
        plain = strip_labels(_text(TURNS))
        ok = evaluate(_text(TURNS), TURNS, 12.5, 2, plain_text=plain)
        self.assertEqual(ok["stats"]["plain_similarity"], 1.0)
        bad = evaluate(_text(TURNS), TURNS, 12.5, 2, plain_text="úplně jiný text hovoru")
        self.assertIn("plain_mismatch", bad["flags"])


class ParseTest(unittest.TestCase):
    def test_parse_and_strip(self):
        parsed, invalid = parse_lines("[SPEAKER_00] Ano.\n\n[SPEAKER_01] Ne.")
        self.assertEqual(parsed, [("SPEAKER_00", "Ano."), ("SPEAKER_01", "Ne.")])
        self.assertEqual(invalid, [])
        self.assertEqual(strip_labels("[SPEAKER_00] Ano.\n[SPEAKER_01] Ne."), "Ano. Ne.")


if __name__ == "__main__":
    unittest.main()
