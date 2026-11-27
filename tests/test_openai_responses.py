import json
import unittest
from unittest.mock import patch

import httpx
import openai
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app import chat
from app.config.settings import settings
from app.utils import openai_client


def response_body(output, status="completed"):
    return {
        "id": "resp_test", "object": "response", "created_at": 1,
        "model": "gpt-6-luna", "status": status, "output": output,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    }


def text_output(text):
    return [{
        "id": "msg_test", "type": "message", "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }]


class ResponsesTests(unittest.TestCase):
    def json_call(self, status="completed", text='{"ok":true}', effort="none"):
        requests = []

        def handle(request):
            self.assertEqual(request.url.path, "/v1/responses")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=response_body(text_output(text), status))

        client = openai.OpenAI(
            api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handle))
        )
        with patch.object(openai_client, "get_openai_client", return_value=client), patch.object(
            settings, "LLM_REASONING_EFFORT", effort
        ):
            result = openai_client.get_openai_json_response(
                "gpt-6-luna", [{"role": "user", "content": "Return JSON"}],
                max_output_tokens=120, temperature=0,
            )
        return result, requests[0]

    def test_json_responses_payload_and_output(self):
        result, body = self.json_call()
        self.assertEqual(json.loads(result), {"ok": True})
        self.assertEqual(body["text"]["format"], {"type": "json_object"})
        self.assertEqual(body["reasoning"], {"effort": "none"})
        self.assertEqual(body["max_output_tokens"], 120)
        self.assertFalse(body["store"])
        self.assertNotIn("messages", body)
        self.assertNotIn("max_tokens", body)

    def test_reasoning_omits_temperature(self):
        _, body = self.json_call(effort="low")
        self.assertNotIn("temperature", body)

    def test_incomplete_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete JSON"):
            self.json_call(status="incomplete")

    def test_empty_output_is_rejected(self):
        with self.assertRaises(ValueError):
            self.json_call(text="")

    def test_chat_responses_tool_round_trip(self):
        requests = []

        def handle(request):
            self.assertEqual(request.url.path, "/v1/responses")
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                output = [{
                    "type": "function_call", "id": "fc_test", "call_id": "call_test",
                    "name": "get_watchlist_tool", "arguments": "{}", "status": "completed",
                }]
            else:
                self.assertTrue(any(
                    item.get("type") == "function_call_output"
                    and item.get("call_id") == "call_test" for item in body["input"]
                ))
                output = text_output("Try this movie.")
            return httpx.Response(200, json=response_body(output))

        def make_model(**kwargs):
            kwargs["api_key"] = "test"
            kwargs["base_url"] = "https://api.openai.com/v1"
            return ChatOpenAI(
                **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle))
            )

        with patch.object(chat, "_llm_with_tools", None), patch.object(
            chat, "ChatOpenAI", side_effect=make_model
        ):
            llm = chat._get_llm()
            user = HumanMessage(content="Pick from my watchlist")
            first = llm.invoke([user])
            self.assertEqual(first.tool_calls[0]["name"], "get_watchlist_tool")
            final = llm.invoke([
                user, first, ToolMessage(content='{"items":[]}', tool_call_id="call_test")
            ])
            self.assertEqual(final.text, "Try this movie.")
            self.assertEqual(chat._turn_context([user, first, final])["answer"], "Try this movie.")
        self.assertFalse(requests[0]["store"])
        self.assertEqual(requests[0]["reasoning"]["effort"], "none")


if __name__ == "__main__":
    unittest.main()
