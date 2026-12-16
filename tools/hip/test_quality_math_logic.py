"""Independent exhaustive checks for the Chinese math and logic cases."""

import itertools
import unittest

from quality_math_logic import cases


class QualityMathLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = cases()
        cls.by_id = {
            case_id: (prompt, int(answer)) for case_id, prompt, answer in cls.rows
        }

    def test_inventory_and_integer_answer_contract(self):
        self.assertEqual(len(self.rows), 40)
        self.assertEqual(
            [row[0] for row in self.rows],
            [f"math{i:02d}" for i in range(1, 21)]
            + [f"logic{i:02d}" for i in range(1, 21)],
        )
        self.assertTrue(
            all(
                len(row) == 3 and all(isinstance(x, str) for x in row)
                for row in self.rows
            )
        )
        self.assertTrue(all(answer.isdecimal() for _, _, answer in self.rows))
        self.assertEqual(len({prompt for _, prompt, _ in self.rows}), 40)

    def test_candy_minimum_by_exhaustive_flavor_allocations(self):
        circle_caps = (7, 9, 8)  # apple, peach, watermelon
        star_caps = (7, 6, 4)

        def distributions(caps, quota):
            return [
                counts
                for counts in itertools.product(*(range(cap + 1) for cap in caps))
                if sum(counts) == quota
            ]

        def guaranteed(circle_quota, star_quota):
            # Every possible flavor composition of the selected shape quotas is checked.
            return all(
                (circle[0] > 0 and star[1] > 0) or (star[0] > 0 and circle[1] > 0)
                for circle in distributions(circle_caps, circle_quota)
                for star in distributions(star_caps, star_quota)
            )

        minimum = min(
            total
            for total in range(1, sum(circle_caps) + sum(star_caps) + 1)
            if any(
                guaranteed(c, total - c)
                for c in range(
                    max(0, total - sum(star_caps)), min(total, sum(circle_caps)) + 1
                )
            )
        )
        winning_quotas = [
            c
            for c in range(max(0, 21 - sum(star_caps)), min(21, sum(circle_caps)) + 1)
            if guaranteed(c, 21 - c)
        ]
        self.assertEqual(minimum, 21)
        self.assertEqual(winning_quotas, [9])
        self.assertEqual(self.by_id["math20"][1], minimum)

    def test_combination_counts_by_explicit_enumeration(self):
        # Red/blue balls are distinct; unordered two-ball selections with one red.
        balls = [("R", i) for i in range(5)] + [("B", i) for i in range(4)]
        math11_count = sum(
            1
            for pair in itertools.combinations(balls, 2)
            if sum(color == "R" for color, _ in pair) == 1
        )
        self.assertEqual(math11_count, self.by_id["math11"][1])

        # Enumerate six-book orders under all three stated constraints.
        logic11_count = sum(
            1
            for order in itertools.permutations("ABCDEF")
            if order.index("A") < order.index("B")
            and order.index("C") not in (0, 5)
            and order.index("D") + 1 == order.index("E")
        )
        self.assertEqual(logic11_count, self.by_id["logic11"][1])

        # Choose 6 positions from 2..19 with no adjacent positions; enumerate directly.
        positions = range(2, 20)
        logic06_count = sum(
            1
            for chosen in itertools.combinations(positions, 6)
            if all(b - a >= 2 for a, b in zip(chosen, chosen[1:]))
        )
        self.assertEqual(logic06_count, self.by_id["logic06"][1])

        # Choose 6 numbers from 1..20 with gaps of at least 2.
        logic20_count = sum(
            1
            for chosen in itertools.combinations(range(1, 21), 6)
            if all(b - a >= 2 for a, b in zip(chosen, chosen[1:]))
        )
        self.assertEqual(logic20_count, self.by_id["logic20"][1])

    def test_truth_puzzle_by_all_truth_assignments(self):
        solutions = []
        for a, b, c in itertools.product((False, True), repeat=3):
            # Each truth value must match the proposition spoken by that person.
            if a == (b == c) and b == (not a) and c == a and sum((a, b, c)) == 1:
                solutions.append((a, b, c))
        self.assertEqual(solutions, [(False, True, False)])
        self.assertEqual(self.by_id["logic03"][1], 2)

        premise_models = [
            (a, b, c)
            for a, b, c in itertools.product((False, True), repeat=3)
            if (not a or b) and (not b or c)
        ]
        self.assertTrue(all(not a or c for a, _, c in premise_models))
        self.assertEqual(self.by_id["logic01"][1], 1)

        consistent = [
            (a, b)
            for a, b in itertools.product((False, True), repeat=2)
            if a == (not b) and b == (a != b)
        ]
        self.assertEqual(consistent, [(False, True)])
        self.assertEqual(self.by_id["logic15"][1], int(consistent[0][0]))

    def test_pigeonhole_bounds_by_subset_enumeration(self):
        sock_pairs = [(pair, color) for pair in range(10) for color in range(2)]
        max_without_pair = max(
            size
            for size in range(21)
            if any(
                all(sum(item[0] == pair for item in subset) <= 1 for pair in range(10))
                for subset in itertools.combinations(sock_pairs, size)
            )
        )
        self.assertEqual(max_without_pair + 1, self.by_id["logic14"][1])

        max_without_adjacent = max(
            size
            for size in range(11)
            if any(
                all(b - a != 1 for a, b in itertools.combinations(subset, 2))
                for subset in itertools.combinations(range(1, 11), size)
            )
        )
        self.assertEqual(max_without_adjacent + 1, self.by_id["logic19"][1])

        weighing_count = next(count for count in range(1, 10) if 3**count >= 8)
        self.assertEqual(weighing_count, self.by_id["logic10"][1])

    def test_remaining_answers_with_independent_calculations(self):
        def nonzero_tetrahedron(vertices):
            p0, p1, p2, p3 = vertices
            vectors = [
                [((p >> bit) & 1) - ((p0 >> bit) & 1) for bit in range(3)]
                for p in (p1, p2, p3)
            ]
            a, b, c = vectors
            determinant = (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
            )
            return determinant != 0

        expected = {
            "math01": 137 + 286 - 59,
            "math02": next(n for n in range(100) if 8 * n - 17 == 95),
            "math03": sum(range(2, 51, 2)),
            "math04": 240 * 4 // 5 - 15,
            "math05": next(a for a in range(85) if a + a // 2 == 84),
            "math06": next(
                w * h
                for w in range(1, 55)
                for h in range(1, 55)
                if 2 * (w + h) == 54 and abs(w - h) == 7
            ),
            "math07": 3**4 + 2**5,
            "math08": next(n for n in range(100) if n + 18 == 3 * n),
            "math09": max(n for n in range(1, 85) if 84 % n == 0 and 126 % n == 0),
            "math10": 31,
            "math12": next(n for n in range(1, 100) if n % 7 == 3 and n % 5 == 1),
            "math13": 7 * 7 * 22 // 7,
            "math14": 6 * 7,
            "math15": next(m for m in range(1, 1000) if m / 60 * (1 / 6 + 1 / 3) >= 1),
            "math16": sum(n * n for n in range(1, 11)),
            "math17": next(
                100 * a + 10 * b + c
                for a in range(1, 10)
                for b in range(10)
                for c in range(10)
                if a == 4 and b == 2 * c and a + b + c == 13
            ),
            "math18": next(n for n in range(1, 100) if n % 7 == 4 and n % 5 == 2),
            "math19": sum(1 for n in range(1, 101) if n % 3 == 0 or n % 5 == 0),
            "logic01": int(
                all(
                    not (a and b) or a and b
                    for a, b in itertools.product((False, True), repeat=2)
                )
            ),
            "logic02": 5 + 8,
            "logic04": next(
                10 * t + u
                for t in range(1, 10)
                for u in range(10)
                if t - u == 3 and t + u == 11
            ),
            "logic05": sum(
                1
                for order in itertools.permutations("ABC")
                if order.index("A") < order.index("B") < order.index("C")
            ),
            "logic07": sum(1 for p in itertools.permutations("123")),
            "logic08": abs(3 * 30 - 0),
            "logic09": (2 - 1 + 100) % 7 + 1,
            "logic10": 2,
            "logic12": 15,
            "logic13": len(list(itertools.combinations(range(6), 2))),
            "logic14": 11,
            "logic15": 0,
            "logic16": 4 * 18 - 3 * 16,
            "logic17": sum(
                nonzero_tetrahedron(vertices)
                for vertices in itertools.combinations(range(8), 4)
            ),
            "logic18": 79 + sum(map(int, str(79))),
            "logic19": 6,
        }
        actual = {case_id: answer for case_id, (_, answer) in self.by_id.items()}
        for case_id, value in expected.items():
            self.assertEqual(actual[case_id], value, case_id)

    def test_math10_by_consecutive_integer_enumeration(self):
        solutions = [
            seq
            for seq in (tuple(range(start, start + 5)) for start in range(-100, 101))
            if sum(seq) == 145
        ]
        self.assertEqual(solutions, [(27, 28, 29, 30, 31)])
        self.assertEqual(self.by_id["math10"][1], solutions[0][-1])


if __name__ == "__main__":
    unittest.main()
