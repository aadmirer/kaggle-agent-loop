import json
import os
import sys

def sieve(n):
    is_prime = [True] * n
    is_prime[0] = is_prime[1] = False
    for p in range(2, int(n**0.5) + 1):
        if is_prime[p]:
            for i in range(p * p, n, p):
                is_prime[i] = False
    return [i for i, prime in enumerate(is_prime) if prime]

def main():
    target_dir = "/kaggle/working"
    os.makedirs(target_dir, exist_ok=True)
    report_path = os.path.join(target_dir, "report.json")

    primes = sieve(10000)
    prime_count = len(primes)
    prime_largest = primes[-1]
    prime_sum = sum(primes)

    data = {
        "count": prime_count,
        "largest": prime_largest,
        "sum": prime_sum
    }

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception as e:
        print(f"RESULT: FAIL - failed to write {report_path}: {e}")
        return

    # Verify pass conditions
    if not os.path.exists(report_path):
        print("RESULT: FAIL - report.json does not exist")
        return

    try:
        with open(report_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
    except Exception as e:
        print(f"RESULT: FAIL - invalid JSON: {e}")
        return

    if not isinstance(loaded, dict):
        print("RESULT: FAIL - JSON root is not an object")
        return

    expected_keys = {"count", "largest", "sum"}
    if set(loaded.keys()) != expected_keys:
        print(f"RESULT: FAIL - keys mismatch: {set(loaded.keys())} != {expected_keys}")
        return

    if loaded["count"] != prime_count:
        print(f"RESULT: FAIL - count mismatch: {loaded['count']} != {prime_count}")
        return

    if loaded["largest"] != prime_largest:
        print(f"RESULT: FAIL - largest mismatch: {loaded['largest']} != {prime_largest}")
        return

    if loaded["sum"] != 5736396:
        print(f"RESULT: FAIL - sum mismatch: {loaded['sum']} != 5736396")
        return

    print("RESULT: PASS")

if __name__ == "__main__":
    main()
