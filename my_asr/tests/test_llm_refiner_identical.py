"""Testy vynechání LLM, pokud se všechny ASR varianty v okně shodují."""

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("LLM_API_BASE_URL", "http://localhost")
os.environ.setdefault("LLM_API_KEY", "test")
os.environ.setdefault("LLM_MODEL", "test")

import llm_refiner


def _segment(segment_id, start, texts):
    return {
        "id": segment_id,
        "start": start,
        "end": start + 1.0,
        "variants": [{"text": text} for text in texts],
    }


def _llm_input(segments, diarization=False):
    return {
        "language": "cs",
        "diarization": diarization,
        "task": "refine_transcript",
        "segments": segments,
    }


class IdenticalVariantsTests(unittest.TestCase):
    def _refine(self, llm_input, response=None):
        with (
            patch.object(llm_refiner, "build_input_for_llm", return_value=llm_input),
            patch.object(llm_refiner, "call_llm", return_value=response) as call_mock,
            patch.object(llm_refiner, "write_asr_analysis"),
        ):
            result = llm_refiner.refine_transcript({})
        return result, call_mock

    def test_identical_window_skips_llm(self):
        result, call_mock = self._refine(_llm_input([
            _segment(1, 0.0, ["Dobrý den.", "Dobrý den."]),
            _segment(2, 1.0, ["Volám ohledně internetu.", "Volám ohledně internetu."]),
        ]))

        call_mock.assert_not_called()
        self.assertEqual(
            [segment["text"] for segment in result["segments"]],
            ["Dobrý den.", "Volám ohledně internetu."],
        )

    def test_single_difference_sends_whole_window(self):
        result, call_mock = self._refine(
            _llm_input([
                _segment(1, 0.0, ["Dobrý den.", "Dobrý den."]),
                _segment(2, 1.0, ["Volám ohledně internetu.", "Volám vohledně internetu."]),
            ]),
            json.dumps({"segments": [
                {"id": 1, "text": "Dobrý den."},
                {"id": 2, "text": "Volám ohledně internetu."},
            ]}),
        )

        call_mock.assert_called_once()
        targets = [s["id"] for s in call_mock.call_args.args[0]["segments"] if s["scope"] == "target"]
        self.assertEqual(targets, [1, 2])
        self.assertEqual(len(result["segments"]), 2)

    def test_only_differing_window_is_sent(self):
        # Segmenty jsou v různých časových oknech (LLM_WINDOW_SECONDS) a mimo kontext.
        far = llm_refiner.LLM_WINDOW_SECONDS + llm_refiner.LLM_CONTEXT_SECONDS + 10.0
        result, call_mock = self._refine(
            _llm_input([
                _segment(1, 0.0, ["Dobrý den.", "Dobrý den."]),
                _segment(2, far, ["Na shledanou.", "Na slyšenou."]),
            ]),
            json.dumps({"segments": [{"id": 2, "text": "Na shledanou."}]}),
        )

        call_mock.assert_called_once()
        self.assertEqual([s["id"] for s in call_mock.call_args.args[0]["segments"]], [2])
        self.assertEqual(
            [segment["text"] for segment in result["segments"]],
            ["Dobrý den.", "Na shledanou."],
        )

    def test_single_variant_is_not_treated_as_identical(self):
        _, call_mock = self._refine(
            _llm_input([_segment(1, 0.0, ["Dobrý den."])]),
            json.dumps({"segments": [{"id": 1, "text": "Dobrý den."}]}),
        )

        call_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
