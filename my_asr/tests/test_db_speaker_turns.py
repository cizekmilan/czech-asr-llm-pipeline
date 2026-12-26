"""Testy uložení a vrácení strukturovaných promluv (speaker_turns) v DB."""

import os
import tempfile
import unittest

import db


class SpeakerTurnsStorageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_path = db.DB_PATH
        db.DB_PATH = os.path.join(self._tmp.name, "jobs.db")
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self._old_path
        self._tmp.cleanup()

    def _job(self, job_id, options_json):
        db.create_job(job_id, "/tmp/x.wav", 1, 10, options_json, audio_sha256="abc")

    def test_roundtrip_with_diarization(self):
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.48, "end": 3.12, "text": "Dobrý den."},
            {"speaker": "SPEAKER_01", "start": 3.4, "end": 9.85, "text": "Dobrý den, volám…"},
        ]
        self._job("a", '{"diarization":true,"num_speakers":2}')
        db.save_job_result("a", "[SPEAKER_00] Dobrý den.\n[SPEAKER_01] Dobrý den, volám…", 1.5, speaker_turns=turns)

        job = db.decode_speaker_turns(db.get_job("a"))
        self.assertEqual(job["speaker_turns"], turns)
        self.assertNotIn("speaker_turns_json", job)

    def test_without_diarization_is_none(self):
        self._job("b", '{"diarization":false}')
        db.save_job_result("b", "Dobrý den.", 1.0)

        job = db.decode_speaker_turns(db.get_job("b"))
        self.assertIsNone(job["speaker_turns"])

    def test_cache_hit_keeps_turns(self):
        turns = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "Ano."}]
        options = '{"diarization":true,"num_speakers":2}'
        self._job("c", options)
        db.save_job_result("c", "[SPEAKER_00] Ano.", 1.0, speaker_turns=turns)

        cached = db.find_cached_result("abc", options)
        db.create_job(
            "d", "/tmp/y.wav", 1, 10, options, audio_sha256="abc", cache_hit=True,
            transcription_text=cached["transcription_text"],
            speaker_turns_json=cached["speaker_turns_json"],
        )
        self.assertEqual(db.decode_speaker_turns(db.get_job("d"))["speaker_turns"], turns)

    def test_migration_adds_column(self):
        import sqlite3
        db.DB_PATH = os.path.join(self._tmp.name, "old.db")
        conn = sqlite3.connect(db.DB_PATH)
        conn.execute(
            "CREATE TABLE jobs (id TEXT PRIMARY KEY, filepath TEXT NOT NULL, priority INTEGER NOT NULL,"
            " duration_seconds INTEGER NOT NULL, status INTEGER NOT NULL, transcription_text TEXT,"
            " processing_seconds INTEGER, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.commit()
        conn.close()
        db.init_db()
        conn = sqlite3.connect(db.DB_PATH)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        conn.close()
        self.assertIn("speaker_turns_json", columns)


if __name__ == "__main__":
    unittest.main()
