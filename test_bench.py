import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch
from bench import constrained_run, letter_ids, close_reasoning, answer_format


class Tokenizer:
    eos_token_id = 998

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
        self.enterContext(patch("bench.structured_choice", side_effect=lambda choices: Obj(choice=choices)))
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
        self.assertEqual(params["structured_outputs"].choice, ["A", "B"])
        self.assertEqual(params["temperature"], 0.)
        self.assertEqual(params["presence_penalty"], 0.)

    def test_thinking(self):
        for capped, ids in [(True, [40,41]), (False,[40,999])]:
            self.llm.generate.side_effect = [[result(ids,"length" if capped else "stop")], [result([66])]]
            out = self.run_case("on",2)
            self.assertEqual((out["answer"],out["capped"],out["tokens"]), ("B",capped,3))
            prompts, params = self.llm.generate.call_args.args
            self.assertEqual(prompts[0]["prompt_token_ids"].count(999),1)
            self.assertEqual(params["max_tokens"],1)
            self.assertEqual(params["allowed_token_ids"],[65,66])

    def test_early_eos(self):
        for original in ([40,998], [40], [998], []):
            with self.subTest(original=original):
                raw = result(list(original), "stop")
                answer = result([66])
                answer.num_cached_tokens = 2
                self.llm.generate.side_effect = [[raw], [answer]]
                out = self.run_case("on", 100)
                self.assertFalse(out["capped"])
                self.assertEqual(out["reasoning_end"], "early_stop")
                self.assertEqual(out["answer_cached_tokens"], 2)
                self.assertEqual(raw.outputs[0].token_ids, original)
                first = self.llm.generate.call_args_list[-2].args[1]
                self.assertEqual((first["temperature"],first["presence_penalty"], first["seed"]),
                                 (1.,1.5,20261225))
                prompts, params = self.llm.generate.call_args.args
                expected = [12]+[t for t in original if t != 998]+[999]+self.tok.encode("\n\nAnswer: ")
                self.assertEqual(prompts[0]["prompt_token_ids"], expected)
                self.assertEqual(params["temperature"], 0.)
                self.assertEqual(params["presence_penalty"], 0.)

    def test_delimiter_on_budget_boundary(self):
        self.assertEqual(close_reasoning(result([40,999]).outputs[0],999,998), ([40,999],"natural"))
        with self.assertRaises(ValueError):
            close_reasoning(result([40],"abort").outputs[0],999,998)

    def test_space_joins_letter(self):
        class Merged(Tokenizer):
            def encode(self, text, add_special_tokens=False):
                if text.endswith((" A"," B")):
                    return super().encode(text[:-2])+[357 if text[-1]=="A" else 417]
                return super().encode(text)
            def decode(self, ids):
                return "".join({357:" A",417:" B"}.get(i,chr(i)) for i in ids)
        self.tok = Merged()
        self.llm.generate.side_effect = [[result([40,999],"stop")],[result([417])]]
        self.assertEqual(self.run_case("on", 50)["answer"],"B")
        prompts, params = self.llm.generate.call_args.args
        self.assertEqual(params["structured_outputs"].choice, [" A"," B"])
        self.assertEqual(params["allowed_token_ids"], [357,417])
        self.assertEqual(prompts[0]["prompt_token_ids"]+[417],
                         [12,40,999]+self.tok.encode("\n\nAnswer: B"))
        self.assertEqual(answer_format(self.tok,2,False),([],["A","B"],[65,66]))

    def test_mixed_choice_counts_preserve_order(self):
        self.rows = [dict(uuid=str(i), question="test", options=["x"]*n)
                     for i,n in enumerate([10,4,9])]
        answers = [result([ord(c)]) for c in "JDI"]
        for mode in ("on", "off"):
            trace = [[result([999],"stop") for _ in self.rows]] if mode=="on" else []
            self.llm.generate.side_effect = trace + [answers]
            rows = constrained_run(self.llm,self.tok,dict,self.rows,mode,1)
            params = self.llm.generate.call_args.args[1]
            self.assertEqual([len(p["allowed_token_ids"]) for p in params],[10,4,9])
            self.assertEqual([p["structured_outputs"].choice[-1] for p in params],list("JDI"))
            self.assertEqual([row["answer"] for row in rows],list("JDI"))
        self.llm.generate.side_effect = [[result([ord(c)]) for c in "JEI"]]
        with self.assertRaisesRegex(ValueError,"Expected one valid"):
            self.run_case()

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
