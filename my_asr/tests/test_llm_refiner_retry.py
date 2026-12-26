"""Testy opravy neúplných odpovědí LLM refineru."""

import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("LLM_API_BASE_URL", "http://localhost")
os.environ.setdefault("LLM_API_KEY", "test")
os.environ.setdefault("LLM_MODEL", "test")

import llm_refiner


def _llm_input():
    return {
        "language": "cs",
        "diarization": False,
        "task": "refine_transcript",
        "segments": [
            {
                "id": 1,
                "start": 0.0,
                "end": 1.0,
                "variants": [{"text": "první"}, {"text": "prvni"}],
            },
            {
                "id": 2,
                "start": 1.0,
                "end": 2.0,
                "variants": [{"text": "druhý"}, {"text": "druhy"}],
            },
        ],
    }


class LlmRefinerRetryTests(unittest.TestCase):
    def _refine(self, responses):
        requests = []

        def call_llm(payload):
            requests.append(payload)
            return responses[len(requests) - 1]

        with (
            patch.object(llm_refiner, "build_input_for_llm", return_value=_llm_input()),
            patch.object(llm_refiner, "call_llm", side_effect=call_llm),
            patch.object(llm_refiner, "write_asr_analysis"),
        ):
            result = llm_refiner.refine_transcript({})
        return result, requests

    def test_retries_only_missing_target_with_original_context(self):
        result, requests = self._refine([
            json.dumps({"segments": [{"id": 1, "text": "První"}]}),
            json.dumps({"segments": [{"id": 2, "text": "Druhý"}]}),
        ])

        self.assertEqual([segment["text"] for segment in result["segments"]], ["První", "Druhý"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            [(segment["id"], segment["scope"]) for segment in requests[1]["segments"]],
            [(1, "context"), (2, "target")],
        )

    def test_retries_invalid_json_with_the_same_targets(self):
        result, requests = self._refine([
            "{invalid",
            json.dumps({"segments": [
                {"id": 1, "text": "První"},
                {"id": 2, "text": "Druhý"},
            ]}),
        ])

        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            [segment["scope"] for segment in requests[1]["segments"]],
            ["target", "target"],
        )

    def test_fails_after_second_incomplete_response(self):
        with (
            patch.object(llm_refiner, "build_input_for_llm", return_value=_llm_input()),
            patch.object(llm_refiner, "call_llm", return_value=json.dumps({"segments": [
                {"id": 1, "text": "První"},
            ]})) as call_mock,
            patch.object(llm_refiner, "write_asr_analysis") as analysis_mock,
        ):
            with self.assertRaisesRegex(RuntimeError, "omitted target segment ids.*2"):
                llm_refiner.refine_transcript({})

        self.assertEqual(call_mock.call_count, 2)
        analysis_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
