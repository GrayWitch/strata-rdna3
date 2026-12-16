"""Deterministic long-context retrieval and synthesis benchmark material."""

from __future__ import annotations


_VALUES = (17, 23, 31, 12, 44, 19, 28, 36, 15, 41)
_NAMES = (
    "cedar",
    "quartz",
    "harbor",
    "violet",
    "copper",
    "maple",
    "delta",
    "silver",
    "cobalt",
    "amber",
)


def document(lines: int) -> str:
    """Build a fixed-size log with ten authoritative facts spread across it."""
    if not isinstance(lines, int) or isinstance(lines, bool) or lines < 1:
        raise ValueError("lines must be a positive integer")

    # At least 100 rows gives the first and last evidence records distinct,
    # auditable positions near 1% and 99%, even for small requested sizes.
    count = max(lines, 100)
    rows = [
        f"LOG seq={i:07d} node={i % 97:02d} checksum={(i * 7919) % 100003:06d} event=heartbeat"
        for i in range(count)
    ]
    for i, (name, value) in enumerate(zip(_NAMES, _VALUES), 1):
        # The exact current ID is the only authoritative value; nearby lookalike
        # IDs and a retired revision carry plausible but obsolete numbers.
        pos = round(0.01 * count + (i - 1) * 0.98 * count / 9)
        rows[pos] = (
            f"[CURRENT R{i:02d}-A] {name} station cargo count {value}; ACTIVE. "
            f"Lookalike R{i:02d}-B test count {value + 100}; retired R{i:02d}-A rev0 count {value + 7}."
        )
    return "\n".join(rows)


def cases() -> list[tuple[str, str, str]]:
    """Return ten exact lookups and ten multi-record synthesis questions."""
    result = [
        (
            f"retrieval{i:02d}",
            f"当前 ACTIVE 记录 R{i:02d}-A 中，{name} 站的 cargo count 是多少？",
            str(value),
        )
        for i, (name, value) in enumerate(zip(_NAMES, _VALUES), 1)
    ]
    result.extend(
        (
            (
                "synthesis01",
                "取 R01-A、R03-A、R05-A、R07-A、R09-A 中 cargo count 大于 20 的记录，求这些 count 之和。",
                "103",
            ),
            (
                "synthesis02",
                "将 R01-A、R06-A、R10-A 的 cargo count 相加，再除以 6，余数是多少？",
                "5",
            ),
            (
                "synthesis03",
                "取 R01-A、R03-A、R05-A、R08-A、R10-A 的 cargo count，按从小到大排列后，中位数是多少？",
                "36",
            ),
            (
                "synthesis04",
                "在 R02-A、R04-A、R06-A、R08-A、R10-A 中，有几条 cargo count 不低于 20？",
                "3",
            ),
            (
                "synthesis05",
                "将 R01-A、R05-A、R10-A 的 cargo count 相加，再除以 7，余数是多少？",
                "4",
            ),
            (
                "synthesis06",
                "将 R02-A 与 R08-A 的 cargo count 之和乘以 2，结果是多少？",
                "118",
            ),
            (
                "synthesis07",
                "在 R02-A、R05-A、R07-A、R10-A 中，cargo count 严格大于 25 的记录有几条？",
                "3",
            ),
            (
                "synthesis08",
                "在 R01-A、R04-A、R06-A、R09-A 中，有几条 cargo count 至少为 15？",
                "3",
            ),
            (
                "synthesis09",
                "将 R02-A、R03-A、R08-A、R10-A 的 cargo count 相加，然后减去其中最大值，结果是多少？",
                "90",
            ),
            (
                "synthesis10",
                "取 R01-A、R02-A、R06-A、R07-A、R10-A 的 cargo count，其中位数再乘以 3，结果是多少？",
                "69",
            ),
        )
    )
    return result


if __name__ == "__main__":
    print(document(1000))
