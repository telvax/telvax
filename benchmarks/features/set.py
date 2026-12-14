"""The Python half of benchmarks/features/set.tvx: the same work, the same checksum."""


def set_work(n: int) -> int:
    s = set()
    for i in range(n):
        s.add(i)
    found = 0
    for i in range(n):
        if i in s:
            found += 1
    evens = {i for i in range(n) if i % 2 == 0}
    both = s | evens
    common = s & evens
    diff = s - evens
    return found + len(both) + len(common) + len(diff)


if __name__ == "__main__":
    import sys

    print(set_work(int(sys.argv[1])))
