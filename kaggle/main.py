import json
import os
from pathlib import Path


def sieve_primes_below(n):
    if n <= 2:
        return []
    sieve = [True] * n
    sieve[0] = sieve[1] = False
    for i in range(2, int(n**0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n, i):
                sieve[j] = False
    return [i for i, is_prime in enumerate(sieve) if is_prime]


report_path = Path("/kaggle/working/report.json")
report_path.parent.mkdir(parents=True, exist_ok=True)

primes = sieve_primes_below(10000)
count = len(primes)
largest = primes[-1] if primes else None
total_sum = sum(primes)

report_data = {"count": count, "largest": largest, "sum": total_sum}

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=2)

# Verification
if not report_path.is_file():
    print(f"RESULT: FAIL ({report_path} does not exist)")
else:
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        expected_keys = {"count", "largest", "sum"}
        if set(loaded.keys()) != expected_keys:
            print(
                f"RESULT: FAIL (expected keys {expected_keys}, got {set(loaded.keys())})"
            )
        elif loaded["count"] != 1229:
            print(f"RESULT: FAIL (expected count 1229, got {loaded['count']})")
        elif loaded["largest"] != 9973:
            print(
                f"RESULT: FAIL (expected largest 9973, got {loaded['largest']})"
            )
        elif loaded["sum"] != 5736396:
            print(f"RESULT: FAIL (expected sum 5736396, got {loaded['sum']})")
        else:
            print("RESULT: PASS")
    except Exception as e:
        print(f"RESULT: FAIL (failed to read or parse JSON: {e})")
