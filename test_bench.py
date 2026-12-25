import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock
from bench import constrained_run, letter_ids


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [999] if text == "</think>" else list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def convert_tokens_to_ids(self, token):
        return self.encode(token)[0]

    def apply_chat_template(self, *args, **kwargs):
        return "test"


def result(ids, reason="length"):
    return Obj(prompt_token_ids=[12], outputs=[Obj(token_ids=ids, finish_reason=reason)])


class TestAnswer(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(question="test", options=["x","y"], uuid="example")]
        self.llm = Mock()
        self.tok = Tokenizer()

    def run_case(self, mode="off", limit=1):
        return constrained_run(self.llm, self.tok, dict, self.rows, mode, limit)[0]

    def test_direct(self):
        self.llm.generate.return_value = [result([65])]
        self.assertEqual(self.run_case()["answer"], "A")
        params = self.llm.generate.call_args.args[1]
        self.assertEqual(params["allowed_token_ids"], [65,66])
        self.assertEqual(params["max_tokens"], 1)

    def test_thinking(self):
        for capped, ids in [(True, [40,41]), (False,[40,999])]:
            self.llm.generate.side_effect = [[result(ids,"length" if capped else "stop")], [result([66])]]
            out = self.run_case("on",2)
            self.assertEqual((out["answer"],out["capped"],out["tokens"]), ("B",capped,3))
            prompts, params = self.llm.generate.call_args.args
            self.assertEqual(prompts[0]["prompt_token_ids"].count(999),1)
            self.assertEqual(params["max_tokens"],1)
            self.assertEqual(params["allowed_token_ids"],[65,66])

    def test_reject_invalid(self):
        for ids in ([],[67],[65,66]):
            self.llm.generate.return_value = [result(ids)]
            with self.assertRaises(ValueError):
                self.run_case()
        with self.assertRaises(ValueError):
            self.run_case("off",2)
        self.tok.encode = Mock(return_value=[12,13])
        with self.assertRaises(ValueError):
            letter_ids(self.tok,10)
