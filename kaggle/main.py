def sieve(limit):
    is_prime = [True] * limit
    is_prime[0] = is_prime[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if is_prime[i]:
            for j in range(i * i, limit, i):
                is_prime[j] = False
    return [i for i, prime in enumerate(is_prime) if prime]

primes = sieve(10000)
count = len(primes)
largest = primes[-1] if primes else None

print(f"Count: {count}")
print(f"Largest prime: {largest}")

if count == 1229 and largest == 9973:
    print("RESULT: PASS")
else:
    print(f"Mismatch: expected count=1229, largest=9973; got count={count}, largest={largest}")
    print("RESULT: FAIL")
