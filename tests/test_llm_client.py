"""Offline tests for the Ollama client, the output schema and the extraction loop (no server needed)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from aster_vale import extract as ex
from aster_vale import llm_client as lc
from aster_vale.output_schema import EXTRACTION_SCHEMA, TIME_SPEC
from aster_vale.timeparse import DAY_KINDS

from tests.test_combine import ext as valid_extraction

RECORD = {
    "transcript_id": "T-1",
    "call_started_at": "2026-11-09T14:00:00+05:30",
    "timezone": "Asia/Kolkata",
    "transcript": "Agent: Hello\nCustomer: Hi, I have knee pain",
}


def ok_payload(content: str, pt: int = 100, ct: int = 20) -> dict:
    return {"model": "m", "message": {"role": "assistant", "content": content},
            "prompt_eval_count": pt, "eval_count": ct, "done_reason": "stop"}


class ServerSelection(unittest.TestCase):
    def test_local_app_when_no_key(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(lc.api_base(), lc.LOCAL_API_BASE)
            self.assertNotIn("Authorization", lc._headers())

    def test_cloud_when_key_set(self):
        with mock.patch.dict("os.environ", {"OLLAMA_API_KEY": "k"}, clear=True):
            self.assertEqual(lc.api_base(), lc.CLOUD_API_BASE)
            self.assertEqual(lc._headers()["Authorization"], "Bearer k")

    def test_explicit_base_wins_and_key_not_sent_to_localhost(self):
        env = {"OLLAMA_API_KEY": "k", "OLLAMA_API_BASE": "http://127.0.0.1:11434/"}
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertEqual(lc.api_base(), "http://127.0.0.1:11434")
            self.assertNotIn("Authorization", lc._headers())

    def test_remote_without_key_fails_clearly(self):
        with mock.patch.dict("os.environ", {"OLLAMA_API_BASE": "https://ollama.com"}, clear=True):
            with self.assertRaises(lc.LLMError):
                lc._headers()


class ThinkMapping(unittest.TestCase):
    def test_levels(self):
        self.assertIsNone(lc._think_value("qwen2.5:3b", None))
        self.assertIs(lc._think_value("qwen3:8b", "none"), False)
        self.assertIs(lc._think_value("qwen3:8b", "high"), True)
        self.assertEqual(lc._think_value("gpt-oss:120b", "medium"), "medium")


class ChatRequest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict("os.environ", {}, clear=True)
        self.env.start()
        self.sleep = mock.patch.object(lc.time, "sleep")
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        self.env.stop()

    def test_body_carries_settings_and_schema(self):
        seen = {}

        def fake(url, body, timeout):
            seen.update(url=url, body=body)
            return 200, {}, ok_payload("{}")

        with mock.patch.object(lc, "_request", fake):
            comp = lc.chat([{"role": "user", "content": "x"}], lc.GenerationSettings())
        body = seen["body"]
        self.assertTrue(seen["url"].endswith("/api/chat"))
        self.assertIs(body["format"], EXTRACTION_SCHEMA)
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["temperature"], 0.0)
        self.assertEqual(body["options"]["seed"], 7)
        self.assertGreaterEqual(body["options"]["num_ctx"], 8192)
        self.assertNotIn("think", body)
        self.assertEqual(comp.usage["prompt_tokens"], 100)
        self.assertEqual(comp.usage["completion_tokens"], 20)

    def test_plain_json_mode_when_schema_off(self):
        captured = {}
        with mock.patch.object(lc, "_request", lambda u, b, t: (captured.update(b=b), (200, {}, ok_payload("{}")))[1]):
            lc.chat([], lc.GenerationSettings(structured_output=False))
        self.assertEqual(captured["b"]["format"], "json")

    def test_retries_server_error_then_succeeds(self):
        answers = iter([(503, {}, {"error": "busy"}), (200, {}, ok_payload("{}"))])
        with mock.patch.object(lc, "_request", lambda u, b, t: next(answers)):
            comp = lc.chat([], lc.GenerationSettings())
        self.assertEqual(comp.attempts, 2)

    def test_client_error_is_not_retried(self):
        calls = []
        with mock.patch.object(lc, "_request", lambda u, b, t: (calls.append(1), (404, {}, {"error": "model not found"}))[1]):
            with self.assertRaisesRegex(lc.LLMError, "404"):
                lc.chat([], lc.GenerationSettings())
        self.assertEqual(len(calls), 1)

    def test_no_credits_fails_fast(self):
        calls = []
        payload = {"error": "Add usage credits or subscribe"}
        with mock.patch.object(lc, "_request", lambda u, b, t: (calls.append(1), (429, {}, payload))[1]):
            with self.assertRaisesRegex(lc.LLMError, "quota"):
                lc.chat([], lc.GenerationSettings())
        self.assertEqual(len(calls), 1)


class SchemaMatchesPipeline(unittest.TestCase):
    def test_top_level_keys_match_extract(self):
        self.assertEqual(tuple(EXTRACTION_SCHEMA["properties"]), ex.TOP_KEYS)
        self.assertEqual(EXTRACTION_SCHEMA["required"], list(ex.TOP_KEYS))

    def test_enums_match_checker(self):
        props = EXTRACTION_SCHEMA["properties"]
        self.assertEqual(set(props["callback"]["properties"]["status"]["enum"]), ex.CALLBACK_STATUS)
        self.assertEqual(set(props["next_step"]["properties"]["primary"]["enum"]), ex.NEXT_STEPS)
        self.assertEqual(set(props["blockers"]["properties"]["primary"]["enum"]), ex.BLOCKERS | {"tie", "none"})
        self.assertEqual(set(TIME_SPEC["properties"]["day_kind"]["enum"]), DAY_KINDS)

    def test_every_object_is_closed_and_fully_required(self):
        def walk(node):
            if node.get("type") == "object":
                self.assertFalse(node["additionalProperties"])
                self.assertEqual(set(node["required"]), set(node["properties"]))
                for child in node["properties"].values():
                    walk(child)
            if node.get("type") == "array":
                walk(node["items"])
        walk(EXTRACTION_SCHEMA)


class ExtractLoop(unittest.TestCase):
    def test_repair_turn_then_cache(self):
        good = valid_extraction()
        replies = iter(["not json at all", json.dumps(good)])
        convos = []

        def fake_chat(messages, settings):
            convos.append(messages)
            return lc.Completion(content=next(replies), usage={"prompt_tokens": 10, "completion_tokens": 5})

        with tempfile.TemporaryDirectory() as d:
            got, meta = ex.extract(RECORD, lc.GenerationSettings(), cache_dir=Path(d), chat_fn=fake_chat)
            self.assertEqual(got, good)
            self.assertEqual(meta["repairs"], 1)
            self.assertEqual(meta["usage"]["prompt_tokens"], 20)
            self.assertIn("problems", convos[1][-1]["content"])
            # second call is served from the cache without touching the model
            again, meta2 = ex.extract(RECORD, lc.GenerationSettings(), cache_dir=Path(d),
                                      chat_fn=lambda m, s: self.fail("cache miss"))
            self.assertEqual(again, good)
            self.assertTrue(meta2["cached"])

    def test_cache_key_ignores_timeouts_but_not_model(self):
        msgs = ex.build_messages(RECORD)
        base = lc.GenerationSettings()
        self.assertEqual(ex.cache_key(msgs, base), ex.cache_key(msgs, lc.GenerationSettings(timeout_s=5, max_retries=1)))
        self.assertNotEqual(ex.cache_key(msgs, base), ex.cache_key(msgs, lc.GenerationSettings(model="qwen2.5:7b")))

    def test_gold_fields_never_reach_the_prompt(self):
        rec = {**RECORD, "disposition": "SECRET_GOLD_LABEL"}
        from run import INPUT_FIELDS
        clean = {k: rec.get(k) for k in INPUT_FIELDS}
        text = json.dumps(ex.build_messages(clean))
        self.assertNotIn("SECRET_GOLD_LABEL", text)


if __name__ == "__main__":
    unittest.main()
