def sieve(n):
    is_prime = [True] * n
    is_prime[0] = is_prime[1] = False
    for p in range(2, int(n**0.5) + 1):
        if is_prime[p]:
            for i in range(p * p, n, p):
                is_prime[i] = False
    return [i for i, prime in enumerate(is_prime) if prime]


def main():
    primes = sieve(10000)
    count = len(primes)
    largest = primes[-1] if primes else None

    print(f"Count: {count}")
    print(f"Largest prime: {largest}")

    if count == 1229 and largest == 9973:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")


if __name__ == "__main__":
    main()
