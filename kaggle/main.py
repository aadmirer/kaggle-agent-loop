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


primes = sieve_primes_below(10000)
count = len(primes)
largest = primes[-1] if primes else None

print(f"Count: {count}")
print(f"Largest prime: {largest}")

if count == 1229 and largest == 9973:
    print("RESULT: PASS")
else:
    print(
        f"RESULT: FAIL (expected count=1229, largest=9973; got count={count}, largest={largest})"
    )
