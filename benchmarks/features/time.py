"""The Python half of benchmarks/features/time.tvx: the same work, the same checksum."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def time_work(n: int) -> int:
    zone = ZoneInfo("America/Sao_Paulo")
    start = datetime.fromtimestamp(1_700_000_000, timezone.utc)
    total = 0
    for i in range(n):
        dt = start + timedelta(days=i)
        total += dt.year + dt.month + dt.day + dt.hour
        total += 1 if dt.astimezone(zone).utcoffset() is not None else -1
    return total


if __name__ == "__main__":
    import sys

    print(time_work(int(sys.argv[1])))
