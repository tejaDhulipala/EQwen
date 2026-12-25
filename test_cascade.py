import unittest
import random
from cascade import priorities, SEED


class TestRank(unittest.TestCase):
    def test_rank(self):
        scores=[4,9,2,9,9]
        ranks=priorities(scores)
        self.assertEqual([i for i,r in enumerate(ranks) if r<2],[1,3])
        self.assertEqual(priorities([-.2,-.1,-1]), [1,0,2])
        self.assertEqual(priorities([.8,.4,.7]), [0,2,1])
        rng=random.Random(SEED)
        for _ in range(10):
            x=[rng.randrange(-3,4) for _ in range(255)]
            top=[i for i,r in enumerate(priorities(x)) if r<128]
            self.assertEqual(top,sorted(sorted(range(len(x)),key=lambda i:(-x[i],i))[:128]))

    def test_bad_score(self):
        with self.assertRaises(ValueError):
            priorities([0,float("nan")])


class TestReplay(unittest.TestCase):
    def test_tail(self):
        from audit_cascade import random_tail
        self.assertAlmostEqual(random_tail(2,1,1,2,1), 3/6)
        self.assertAlmostEqual(random_tail(2,1,1,2,2), 1/6)
        self.assertAlmostEqual(random_tail(2,1,1,2,-1),1)

    def test_changes(self):
        from audit_cascade import combine
        def pred(c):
            return dict(answer=c,capped=False,reasoning_end="natural")
        rows=[dict(uuid=i,answer_letter="A") for i in range(3)]
        x=combine(rows,[pred(c) for c in "AAB"],[1,0,1],{0:pred("B"),2:pred("A")})
        self.assertEqual((x["correct"],x["gained"],x["lost"]),(2,1,1))
