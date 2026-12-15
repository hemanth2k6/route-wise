import importlib.util
import unittest

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None


@unittest.skipUnless(HAS_PYDANTIC, "pydantic is not installed in this environment")
class TestModels(unittest.TestCase):
    def test_chat_request_valid(self) -> None:
        from llm_gateway.models import ChatRequest

        req = ChatRequest.model_validate(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )
        self.assertEqual(len(req.messages), 1)
        self.assertEqual(req.messages[0].role, "user")
        self.assertEqual(req.messages[0].content, "Hello")

    def test_chat_request_requires_non_empty_messages(self) -> None:
        from pydantic import ValidationError

        from llm_gateway.models import ChatRequest

        with self.assertRaises(ValidationError):
            ChatRequest.model_validate({"messages": []})

    def test_chat_response_valid(self) -> None:
        from llm_gateway.models import ChatResponse

        resp = ChatResponse.model_validate(
            {"answer": "Hi there!", "model_used": "cheap-model", "cost": 0.0003}
        )
        self.assertEqual(resp.answer, "Hi there!")
        self.assertEqual(resp.model_used, "cheap-model")
        self.assertAlmostEqual(resp.cost, 0.0003)


if __name__ == "__main__":
    unittest.main()
