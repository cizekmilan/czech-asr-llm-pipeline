"""Testy párování ASR variant podle společných VAD úseků."""

import os
import unittest

os.environ.setdefault("LLM_API_BASE_URL", "http://localhost")
os.environ.setdefault("LLM_API_KEY", "test")
os.environ.setdefault("LLM_MODEL", "test")

import llm_refiner


def _asr_result():
    parakeet = {
        "source": {"engine": "parakeet-tdt", "model": "p", "task": "transcribe"},
        "segments": [
            {"start": 0.4, "end": 2.0, "text": "Dobrý den,", "chunk_index": 0},
            {"start": 2.1, "end": 4.9, "text": "volám ohledně internetu.", "chunk_index": 0},
            {"start": 5.8, "end": 7.0, "text": "Kdyby cokoliv volejte.", "chunk_index": 1},
        ],
    }
    whisper = {
        "source": {"engine": "faster-whisper", "model": "w", "task": "transcribe"},
        "segments": [
            # časy slov posunuté přes hranici úseku nemají na párování vliv
            {"start": 0.4, "end": 5.6, "text": "Dobrý den, volám ohledně internetu. Kdyby", "chunk_index": 0},
            {"start": 5.7, "end": 7.0, "text": "cokoliv volejte.", "chunk_index": 1},
        ],
    }
    return {
        "language": "cs",
        "diarization": False,
        "chunks": [
            {"index": 0, "start": 0.4, "end": 5.6},
            {"index": 1, "start": 5.7, "end": 7.1},
            {"index": 2, "start": 8.0, "end": 8.5},  # žádná varianta nic nepřepsala
        ],
        "transcriptions": [parakeet, whisper],
    }


class SharedChunkPairingTests(unittest.TestCase):
    def test_variants_are_grouped_by_chunk(self):
        llm_input = llm_refiner.build_input_for_llm(_asr_result())
        segments = llm_input["segments"]
        self.assertEqual([segment["id"] for segment in segments], [1, 2])
        self.assertEqual((segments[0]["start"], segments[0]["end"]), (0.4, 5.6))
        self.assertEqual(
            [variant["text"] for variant in segments[0]["variants"]],
            ["Dobrý den, volám ohledně internetu.", "Dobrý den, volám ohledně internetu. Kdyby"],
        )
        self.assertEqual(
            [variant["text"] for variant in segments[1]["variants"]],
            ["Kdyby cokoliv volejte.", "cokoliv volejte."],
        )

    def test_word_time_pairing_is_used_without_chunks(self):
        asr_result = _asr_result()
        del asr_result["chunks"]
        _, _, pairing, _ = llm_refiner._pair_variants(asr_result)
        self.assertEqual(pairing, "word-time")


if __name__ == "__main__":
    unittest.main()
