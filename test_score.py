import unittest

from score import parse


class ParseTests(unittest.TestCase):
    def test_bare_choices(self):
        for choice in "ABCDEFGHIJ":
            with self.subTest(choice=choice):
                self.assertEqual(parse(f"  {choice.lower()}\n", False), choice)

    def test_boxed_choices(self):
        for text in (r"\boxed{ C }", r"$\boxed{C}$", r"$$\boxed{C}$$", r"\(\boxed{c}\)"):
            with self.subTest(text=text):
                self.assertEqual(parse(text, False), "C")
                self.assertEqual(parse(f"Some reasoning.\n{text}", False), "C")

    def test_labeled_and_markdown_choices(self):
        for text in (
            "Answer: D",
            "Some reasoning.\n\nFinal Answer: D\n",
            "**D**",
            "`d`",
            "**Answer: D**",
            "**Answer:** **D**",
            "**Answer**: **D**",
            "Answer: **D**",
            "### Final answer: `D`",
            "> Answer: D",
            "```\nD\n```",
            r"Answer: $\boxed{D}$",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse(text, False), "D")

    def test_thinking_uses_only_suffix_after_last_close(self):
        self.assertEqual(parse("<think>Answer: A</think>\n**Answer:** J", True), "J")
        self.assertEqual(parse("</think>Answer: A</think> B", True), "B")
        for text in ("A", "<think>\nAnswer: A", "Answer: A</think>", "</think><think>\nAnswer: A"):
            with self.subTest(text=text):
                self.assertIsNone(parse(text, True))

    def test_final_standalone(self):
        self.assertEqual(parse("Some reasoning.\nA", False), "A")
        self.assertEqual(parse("B</think>Reason.\nA\nA", True), "A")
        self.assertIsNone(parse("</think>A\nB", True))

    def test_ambiguous_and_implicit_choices(self):
        for text in (
            "",
            "K",
            "A or B",
            "A\nB",
            "The correct option is A or B.",
            "Answer: A/B",
            "Answer: A or B",
            "Answer: A\nFinal Answer: B",
            "Answer: A\nSome more reasoning.",
            "Answer: A or B\nAnswer: B",
            "Answer: K",
            r"\boxed{A}\boxed{B}",
            "Answer: A\n" + r"\boxed{B}",
            r"$\boxed{A}",
            "**A*",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse(text, False))

    def test_explicit(self):
        for s in ("The correct option is A.", "Therefore, the correct answer is **A**.", "A.", "A. Mercury"):
            self.assertEqual(parse("</think>"+s, True, ["Mercury","Venus"]), "A")
        for s in ("A. Venus", "Answer: B"+chr(10)+"A. Mercury", "The correct option is A."+chr(10)+"B"):
            self.assertIsNone(parse(s, False, ["Mercury","Venus"]))

    def test_repeated_identical_choices_are_unambiguous(self):
        self.assertEqual(parse("Answer: D\n**Final Answer:** D", False), "D")


if __name__ == "__main__":
    unittest.main()
