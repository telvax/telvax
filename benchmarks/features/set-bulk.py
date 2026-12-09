"""The Python half of benchmarks/features/set-bulk.tvx: bulk set operations, same checksum."""


def set_bulk_work(n: int) -> int:
    xs = list(range(n))
    s = set()
    s.update(xs)
    evens = set(range(n // 2))
    both = s | evens
    common = s & evens
    diff = s - evens
    found = len(s.intersection(xs))
    return found + len(both) + len(common) + len(diff)


if __name__ == "__main__":
    import sys

    print(set_bulk_work(int(sys.argv[1])))
