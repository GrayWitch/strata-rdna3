import unittest
from functools import lru_cache

try:
    from . import quality_short
except ImportError:
    import quality_short


class QualityShortTests(unittest.TestCase):
    @staticmethod
    def traced_code_answers():
        # Recompute results by executing independent miniature traces here,
        # rather than repeating the fixture's answer strings.
        vals = []
        x = 3
        for i in range(1, 5):
            x += i
        vals.append(x)
        a = [2, 5, 7]
        a[0] += a[1]
        a[1] = a[2] - a[0]
        vals.append(a[1])
        n = 29
        steps = 0
        while n > 1:
            n //= 3
            steps += 1
        vals.append(steps)
        vals.append(sum(v if v % 2 else -v for v in [4, 1, 6, 3]))
        x = 1
        for _ in range(3):
            x = 2 * x + 1
        vals.append(x)
        d = {"a": 2, "b": 4}
        d["a"] = d["b"]
        d["b"] = d["a"] + 1
        vals.append(d["a"] + d["b"])
        vals.append(sum(i for i in range(1, 6) if i * i > 10))
        b = [8, 3, 5, 2]
        for j in range(len(b) - 1):
            if b[j] > b[j + 1]:
                b[j], b[j + 1] = b[j + 1], b[j]
        vals.append(b[-1])
        f = 2
        for i in range(1, 5):
            f += 2 * i
        vals.append(f)
        x = 17 % 5
        x = x * 3 + 1
        vals.append(x)
        grid = [[1, 2, 3], [4, 5, 6]]
        vals.append(
            sum(
                v
                for r, row in enumerate(grid)
                for c, v in enumerate(row)
                if (r + c) % 2 == 0
            )
        )
        arr = [2, 4, 6, 8, 10, 12, 14]
        lo, hi, checks = 0, len(arr) - 1, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            checks += 1
            if arr[mid] == 10:
                break
            if arr[mid] < 10:
                lo = mid + 1
            else:
                hi = mid - 1
        vals.append(checks)
        stack = []
        stack.extend([1, 2])
        popped = [stack.pop()]
        stack.append(3)
        popped.append(stack.pop())
        vals.append(sum(popped))

        @lru_cache(None)
        def g(n):
            return 1 if n <= 1 else g(n - 1) + g(n - 2)

        vals.append(g(5))
        x = 0
        for i in range(1, 7):
            if i % 2 == 0:
                x += i
            if i % 3 == 0:
                x -= 1
        vals.append(x)
        s = {1, 2, 4}
        s.add(3)
        s.remove(2)
        s.add(4)
        vals.append(len(s))
        acc = 1
        for v in (2, 3, 4):
            acc = acc * v - 1
        vals.append(acc)
        count = 0
        for ch in "abac":
            count += 2 if ch == "a" else -1
        vals.append(count)
        q = [5, 7]
        q.pop(0)
        q.append(9)
        vals.append(q.pop(0))
        total = 0
        prefix = []
        for v in [3, 1, 4]:
            total += v
            prefix.append(total)
        vals.append(next(v for v in prefix if v > 7))
        return [str(v) for v in vals]

    def test_case_ids_and_counts(self):
        rows = quality_short.cases()
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({row[0] for row in rows}), 40)
        self.assertEqual(
            [row[0] for row in rows],
            [f"code{i:02}" for i in range(1, 21)]
            + [f"chinese{i:02}" for i in range(1, 11)]
            + [f"instruction{i:02}" for i in range(1, 11)],
        )

    def test_expected_answers_and_prompt_contract(self):
        rows = quality_short.cases()
        expected = self.traced_code_answers() + [
            "4",
            "-5",
            "2",
            "935",
            "2",
            "1",
            "2",
            "2",
            "100",
            "1",
            "yes",
            "答案=12",
            "通过",
            "A",
            "1,2,3",
            "false",
            '{"城市":"北京"}',
            "秋",
            "[11]",
            "B-C",
        ]
        self.assertEqual([row[2] for row in rows], expected)
        for ident, prompt, answer in rows:
            self.assertTrue(prompt.strip(), ident)
            self.assertTrue(answer, ident)
            if ident.startswith(("code", "chinese")):
                self.assertRegex(answer, r"-?[0-9]+", ident)
            else:
                self.assertTrue(
                    any(
                        term in prompt
                        for term in (
                            "只输出",
                            "仅输出",
                            "严格输出",
                            "输出恰好",
                            "严格按",
                        )
                    ),
                    ident,
                )


if __name__ == "__main__":
    unittest.main()
