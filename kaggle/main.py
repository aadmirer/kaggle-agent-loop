def compute_primes_below(limit):
    sieve = [True] * limit
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            for j in range(i * i, limit, i):
                sieve[j] = False
    return [i for i, is_prime in enumerate(sieve) if is_prime]


primes = compute_primes_below(10000)
count = len(primes)
largest_prime = primes[-1] if primes else None

print(f"Prime count: {count}")
print(f"Largest prime: {largest_prime}")

if count == 1229 and largest_prime == 9973:
    print("RESULT: PASS")
else:
    print("RESULT: FAIL")
