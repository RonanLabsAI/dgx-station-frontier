"""Append to the two inspected functions inside a disposable sandbox. No model calls."""

import itertools


def check_merge(merge):
    # Integer endpoints allow a simple oracle: each interior cut is joined
    # exactly when an input interval crosses that cut strictly.
    spans = list(itertools.combinations_with_replacement(range(-2, 3), 2))
    count = 0
    for items in itertools.product(spans, repeat=3):
        expected = []
        for x in range(-2, 2):
            if any(a < x < b for a, b in items):
                expected[-1] = (expected[-1][0], x + 1)
            elif any(a == x < b for a, b in items):
                expected.append((x, x + 1))
        original = list(items)
        assert merge(original) == expected and original == list(items), items
        assert merge(iter(items)) == expected, items
        count += 1
    assert merge([]) == []
    print(f"merge: {count} triples (list and iterator) plus empty input")


def check_latest(latest):
    count = 0
    for length in range(5):
        for rows in itertools.product(itertools.product("abc", (-1, 0, 1)), repeat=length):
            first = list(dict.fromkeys(name for name, _ in rows))
            last = dict(rows)
            ranked = sorted(first, key=last.__getitem__, reverse=True)
            for k in (-1, 0, 1, 2, 5):
                assert latest(iter(rows), k) == ranked[: max(0, k)], (rows, k)
                count += 1
    print(f"latest: {count} iterator and k combinations")
