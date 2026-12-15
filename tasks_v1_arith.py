"""v1 tasks, category 'arith'. Same format as tasks.py: T(name, cat, desc, header, py, body, examples, gen, spec)."""
TASKS = []
L = lambda lo=0, hi=8, a=-20, b=20, s=False: ("list", lo, hi, a, b, s)


def T(name, cat, desc, header, py, body, examples, gen=None, spec=None):
    assert spec in ("strong", "weak"), name
    TASKS.append(dict(name=name, cat=cat, desc=desc, header=header.strip("\n"), py=py.strip("\n"),
                      veri=header.strip("\n") + "\n" + body.strip("\n"), examples=examples, gen=gen or {},
                      spec=spec))


# ============================ strong specifications ==========================
T("int_cbrt", "arith",
  "Return the floor of the cube root of n: the largest integer r such that r * r * r <= n. "
  "n may be negative, e.g. int_cbrt(-9) == -3 because (-3)^3 = -27 <= -9 < -8 = (-2)^3.", """
def int_cbrt(n: int) -> int:
    requires -100000 <= n <= 100000
    ensures result * result * result <= n and (result + 1) * (result + 1) * (result + 1) > n
""", """
def int_cbrt(n: int) -> int:
    r = round(abs(n) ** (1 / 3))
    if n < 0:
        r = -r
    while r ** 3 > n:
        r -= 1
    while (r + 1) ** 3 <= n:
        r += 1
    return r
""", """
    let r: int = 0
    if n >= 0:
        while (r + 1) * (r + 1) * (r + 1) <= n:
            r = r + 1
    else:
        while r * r * r > n:
            r = r - 1
    return r
""", [(26,), (-9,), (27,)], {"n": ("int", -100000, 100000)}, "strong")

T("ceil_div", "arith",
  "Return the ceiling of a / b: the smallest integer q such that q * b >= a. b is strictly positive; "
  "a may be zero or negative (ceil_div(-7, 2) == -3).", """
def ceil_div(a: int, b: int) -> int:
    requires b > 0
    ensures result * b >= a and (result - 1) * b < a
""", """
def ceil_div(a: int, b: int) -> int:
    return -((-a) // b)
""", """
    let q: int = a // b
    if q * b < a:
        q = q + 1
    return q
""", [(7, 2), (-7, 2), (6, 3)], {"a": ("int", -60, 60), "b": ("int", 1, 12)}, "strong")

T("trunc_div", "arith",
  "Return the quotient of a divided by b rounded towards zero (as in C or Java, unlike Veri's //, which rounds "
  "down): trunc_div(7, 2) == 3, trunc_div(-7, 2) == -3, trunc_div(7, -2) == -3, trunc_div(-7, -2) == 3. b is not 0.", """
def trunc_div(a: int, b: int) -> int:
    requires b != 0
    ensures abs(result * b) <= abs(a) and abs(a) < abs(result * b) + abs(b) and result * a * b >= 0
""", """
def trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q
""", """
    let q: int = 0
    let r: int = abs(a)
    while r >= abs(b):
        r = r - abs(b)
        q = q + 1
    if a < 0 and b > 0 or a > 0 and b < 0:
        return 0 - q
    return q
""", [(-7, 2), (7, -2), (-6, -3)], {"a": ("int", -60, 60), "b": ("int", -12, 12)}, "strong")

T("mod_inverse", "arith",
  "m is a prime number and a >= 1 is not divisible by m. Return the modular inverse of a modulo m: "
  "the unique x with 1 <= x < m such that (a * x) % m == 1.", """
def mod_inverse(a: int, m: int) -> int:
    requires m >= 2 and a >= 1 and a % m != 0 and all([m % d != 0 for d in range(2, m)])
    ensures 1 <= result < m and (a * result) % m == 1
""", """
def mod_inverse(a: int, m: int) -> int:
    return pow(a, m - 2, m)
""", """
    let x: int = 1
    while (a * x) % m != 1:
        x = x + 1
    return x
""", [(3, 7), (10, 13), (1, 2)], {"a": ("int", 1, 100), "m": ("int", 2, 60)}, "strong")

T("smallest_prime_factor", "arith",
  "Return the smallest prime number that divides n (n >= 2; when n is prime the answer is n itself).", """
def smallest_prime_factor(n: int) -> int:
    requires 2 <= n <= 1000
    ensures 2 <= result <= n and n % result == 0
    ensures all([n % d != 0 for d in range(2, result)])
""", """
def smallest_prime_factor(n: int) -> int:
    return next(d for d in range(2, n + 1) if n % d == 0)
""", """
    let d: int = 2
    while d * d <= n:
        if n % d == 0:
            return d
        d = d + 1
    return n
""", [(91,), (13,), (2,)], {"n": ("int", 2, 1000)}, "strong")

T("next_prime", "arith",
  "Return the smallest prime number strictly greater than n. n may be zero or negative (then the answer is 2).", """
def next_prime(n: int) -> int:
    requires -10 <= n <= 300
    ensures result > n and result >= 2 and all([result % d != 0 for d in range(2, result)])
    ensures all([k < 2 or any([k % d == 0 for d in range(2, k)]) for k in range(n + 1, result)])
""", """
def next_prime(n: int) -> int:
    c = max(n + 1, 2)
    while any(c % d == 0 for d in range(2, int(c ** 0.5) + 1)):
        c += 1
    return c
""", """
    let c: int = n + 1
    if c < 2:
        c = 2
    let found: bool = False
    while not found:
        found = True
        let d: int = 2
        while d * d <= c:
            if c % d == 0:
                found = False
                break
            d = d + 1
        if not found:
            c = c + 1
    return c
""", [(13,), (-5,), (89,)], {"n": ("int", -10, 300)}, "strong")

T("digital_root", "arith",
  "Repeatedly replace n by the sum of its decimal digits until a single digit remains, and return that digit "
  "(n >= 0; digital_root(0) == 0).", """
def digital_root(n: int) -> int:
    requires n >= 0
    ensures 0 <= result <= 9 and result % 9 == n % 9
    ensures (n == 0 and result == 0) or (n > 0 and result >= 1)
""", """
def digital_root(n: int) -> int:
    while n >= 10:
        n = sum(int(c) for c in str(n))
    return n
""", """
    while n >= 10:
        let s: int = 0
        while n > 0:
            s = s + n % 10
            n = n // 10
        n = s
    return n
""", [(38,), (9,), (0,)], {"n": ("int", 0, 1000000)}, "strong")

T("is_power_of_two", "arith",
  "Return True if n is a power of two (1, 2, 4, 8, ...), False otherwise. Zero and negative numbers are not "
  "powers of two.", """
def is_power_of_two(n: int) -> bool:
    requires -100 <= n <= 5000
    ensures result == (n >= 1 and all([n % d != 0 for d in range(3, n + 1, 2)]))
""", """
def is_power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0
""", """
    if n < 1:
        return False
    while n % 2 == 0:
        n = n // 2
    return n == 1
""", [(64,), (96,), (1,)], {"n": ("int", -5, 1100)}, "strong")

T("round_to_multiple", "arith",
  "Round n to the nearest multiple of k (k > 0). When n is exactly halfway between two multiples, round up "
  "(towards the larger one): round_to_multiple(15, 10) == 20 and round_to_multiple(-5, 2) == -4. n may be negative.", """
def round_to_multiple(n: int, k: int) -> int:
    requires k > 0
    ensures result % k == 0 and -k < 2 * (result - n) and 2 * (result - n) <= k
""", """
def round_to_multiple(n: int, k: int) -> int:
    q, r = divmod(n, k)
    return (q + 1) * k if 2 * r >= k else q * k
""", """
    let r: int = n % k
    let base: int = n - r
    if 2 * r >= k:
        return base + k
    return base
""", [(7, 5), (-5, 2), (-13, 10)], {"n": ("int", -60, 60), "k": ("int", 1, 12)}, "strong")

T("nth_prime", "arith",
  "Return the k-th prime number, counting from 1: nth_prime(1) == 2, nth_prime(2) == 3, nth_prime(3) == 5.", """
def nth_prime(k: int) -> int:
    requires 1 <= k <= 25
    ensures result >= 2 and all([result % d != 0 for d in range(2, result)])
    ensures len([p for p in range(2, result) if all([p % d != 0 for d in range(2, p)])]) == k - 1
""", """
def nth_prime(k: int) -> int:
    primes = []
    c = 2
    while len(primes) < k:
        if all(c % p for p in primes):
            primes.append(c)
        c += 1
    return primes[-1]
""", """
    let count: int = 0
    let c: int = 1
    while count < k:
        c = c + 1
        let prime: bool = True
        let d: int = 2
        while d * d <= c:
            if c % d == 0:
                prime = False
                break
            d = d + 1
        if prime:
            count = count + 1
    return c
""", [(1,), (6,), (25,)], {"k": ("int", 1, 25)}, "strong")

T("largest_pow2_divisor", "arith",
  "Return the largest power of two (1, 2, 4, 8, ...) that divides n (n >= 1), e.g. 12 -> 4 and 7 -> 1.", """
def largest_pow2_divisor(n: int) -> int:
    requires 1 <= n <= 5000
    ensures result >= 1 and n % result == 0 and (n // result) % 2 == 1
    ensures all([result % d != 0 for d in range(3, result + 1, 2)])
""", """
def largest_pow2_divisor(n: int) -> int:
    return n & -n
""", """
    let p: int = 1
    while n % 2 == 0:
        n = n // 2
        p = p * 2
    return p
""", [(12,), (7,), (96,)], {"n": ("int", 1, 5000)}, "strong")

T("triangular_index", "arith",
  "Return the largest k >= 0 such that 1 + 2 + ... + k <= n (n >= 0; the empty sum for k = 0 is 0).", """
def triangular_index(n: int) -> int:
    requires n >= 0
    ensures result >= 0 and result * (result + 1) // 2 <= n and (result + 1) * (result + 2) // 2 > n
""", """
def triangular_index(n: int) -> int:
    k = 0
    total = 0
    while total + k + 1 <= n:
        k += 1
        total += k
    return k
""", """
    let k: int = 0
    let s: int = 0
    while s + k + 1 <= n:
        k = k + 1
        s = s + k
    return k
""", [(10,), (9,), (0,)], {"n": ("int", 0, 5000)}, "strong")

T("crt", "arith",
  "Chinese remainder theorem: m >= 2 and n >= 2 have no common divisor greater than 1, 0 <= a < m and 0 <= b < n. "
  "Return the unique x with 0 <= x < m * n such that x % m == a and x % n == b.", """
def crt(a: int, m: int, b: int, n: int) -> int:
    requires m >= 2 and n >= 2 and 0 <= a < m and 0 <= b < n
    requires all([m % d != 0 or n % d != 0 for d in range(2, min(m, n) + 1)])
    ensures 0 <= result < m * n and result % m == a and result % n == b
""", """
def crt(a: int, m: int, b: int, n: int) -> int:
    return next(x for x in range(m * n) if x % m == a and x % n == b)
""", """
    let x: int = a
    while x % n != b:
        x = x + m
    return x
""", [(2, 3, 3, 5), (1, 4, 0, 9), (0, 2, 0, 7)],
  {"a": ("int", 0, 14), "m": ("int", 2, 15), "b": ("int", 0, 14), "n": ("int", 2, 15)}, "strong")

T("is_coprime", "arith",
  "Return True if the positive integers a and b have no common divisor greater than 1, False otherwise "
  "(is_coprime(1, 1) is True).", """
def is_coprime(a: int, b: int) -> bool:
    requires a >= 1 and b >= 1
    ensures result == all([a % d != 0 or b % d != 0 for d in range(2, min(a, b) + 1)])
""", """
def is_coprime(a: int, b: int) -> bool:
    while b:
        a, b = b, a % b
    return a == 1
""", """
    while b != 0:
        let t: int = a % b
        a = b
        b = t
    return a == 1
""", [(8, 15), (12, 18), (1, 1)], {"a": ("int", 1, 60), "b": ("int", 1, 60)}, "strong")


# ============================ weak specifications ============================
T("to_base", "arith",
  "Return the digits of n written in base b, most significant digit first (n >= 0, 2 <= b <= 16; each digit is an "
  "int from 0 to b - 1, and 0 gives [0]).", """
def to_base(n: int, b: int) -> list[int]:
    requires n >= 0 and 2 <= b <= 16
    ensures len(result) >= 1 and all([0 <= d < b for d in result])
    ensures len(result) == 1 or result[0] != 0
""", """
def to_base(n: int, b: int) -> list[int]:
    if n == 0:
        return [0]
    out = []
    while n:
        n, r = divmod(n, b)
        out.append(r)
    return out[::-1]
""", """
    if n == 0:
        return [0]
    let ds: list[int] = []
    while n > 0:
        ds = [n % b] + ds
        n = n // b
    return ds
""", [(10, 2), (255, 16), (0, 7)], {"n": ("int", 0, 5000), "b": ("int", 2, 16)}, "weak")

T("is_palindrome_number", "arith",
  "Return True if the decimal digits of n read the same forwards and backwards (n >= 0; every single-digit number, "
  "including 0, is a palindrome; 10 is not).", """
def is_palindrome_number(n: int) -> bool:
    requires n >= 0
    ensures not result or n == 0 or n % 10 != 0
""", """
def is_palindrome_number(n: int) -> bool:
    s = str(n)
    return s == s[::-1]
""", """
    let r: int = 0
    let m: int = n
    while m > 0:
        r = r * 10 + m % 10
        m = m // 10
    return r == n
""", [(12321,), (10,), (7,)], {"n": ("int", 0, 1500)}, "weak")

T("factorial_trailing_zeros", "arith",
  "Return the number of trailing zeros in the decimal representation of n! (n >= 0), e.g. 10! = 3628800 has 2.", """
def factorial_trailing_zeros(n: int) -> int:
    requires 0 <= n <= 100000
    ensures 0 <= result <= n // 4
""", """
def factorial_trailing_zeros(n: int) -> int:
    count = 0
    for i in range(5, n + 1, 5):
        while i % 5 == 0:
            i //= 5
            count += 1
    return count
""", """
    let z: int = 0
    let p: int = 5
    while p <= n:
        z = z + n // p
        p = p * 5
    return z
""", [(10,), (25,), (3,)], {"n": ("int", 0, 100000)}, "weak")

T("euler_phi", "arith",
  "Return Euler's totient of n: how many integers k with 1 <= k <= n have no common divisor greater than 1 with n "
  "(n >= 1; euler_phi(1) == 1).", """
def euler_phi(n: int) -> int:
    requires 1 <= n <= 200
    ensures 1 <= result <= n
    ensures n <= 2 or result % 2 == 0
""", """
def euler_phi(n: int) -> int:
    result, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1
    if m > 1:
        result -= result // m
    return result
""", """
    let c: int = 0
    for k in range(1, n + 1):
        let x: int = k
        let y: int = n
        while y != 0:
            let t: int = x % y
            x = y
            y = t
        if x == 1:
            c = c + 1
    return c
""", [(9,), (1,), (36,)], {"n": ("int", 1, 200)}, "weak")

T("binomial", "arith",
  "Return the binomial coefficient C(n, k): the number of ways to choose k items among n (0 <= k <= n).", """
def binomial(n: int, k: int) -> int:
    requires 0 <= k <= n <= 30
    ensures result >= 1
    ensures k == 0 or k == n or result >= n
""", """
def binomial(n: int, k: int) -> int:
    row = [1]
    for _ in range(n):
        row = [a + b for a, b in zip([0] + row, row + [0])]
    return row[k]
""", """
    let r: int = 1
    for i in range(k):
        r = r * (n - i) // (i + 1)
    return r
""", [(5, 2), (6, 0), (30, 15)], {"n": ("int", 0, 30), "k": ("int", 0, 30)}, "weak")

T("partition_count", "arith",
  "Return the number of ways to write n as a sum of positive integers, ignoring the order of the terms "
  "(n >= 0). For example partition_count(4) == 5: 4, 3+1, 2+2, 2+1+1, 1+1+1+1; partition_count(0) == 1.", """
def partition_count(n: int) -> int:
    requires 0 <= n <= 40
    ensures result >= 1 and result >= n
""", """
from functools import lru_cache


def partition_count(n: int) -> int:
    @lru_cache(maxsize=None)
    def p(m, largest):
        if m == 0:
            return 1
        return sum(p(m - part, part) for part in range(1, min(m, largest) + 1))
    return p(n, n)
""", """
    let ways: list[int] = [1]
    for i in range(n):
        ways.append(0)
    for part in range(1, n + 1):
        for s in range(part, n + 1):
            ways[s] = ways[s] + ways[s - part]
    return ways[n]
""", [(5,), (1,), (40,)], {"n": ("int", 0, 40)}, "weak")

T("coin_change_ways", "arith",
  "Return the number of ways to pay the amount n using coins of value 1, 2 and 5 (any number of each; the order of "
  "the coins does not matter). n >= 0, and there is exactly 1 way to pay 0.", """
def coin_change_ways(n: int) -> int:
    requires 0 <= n <= 200
    ensures result >= n // 2 + 1
""", """
def coin_change_ways(n: int) -> int:
    return sum((n - 5 * fives) // 2 + 1 for fives in range(n // 5 + 1))
""", """
    let ways: int = 0
    let fives: int = 0
    while 5 * fives <= n:
        let twos: int = 0
        while 5 * fives + 2 * twos <= n:
            ways = ways + 1
            twos = twos + 1
        fives = fives + 1
    return ways
""", [(5,), (2,), (12,)], {"n": ("int", 0, 200)}, "weak")

T("sum_of_divisors", "arith",
  "Return the sum of all positive divisors of n, including 1 and n itself (n >= 1), e.g. 12 -> 1+2+3+4+6+12 = 28.", """
def sum_of_divisors(n: int) -> int:
    requires 1 <= n <= 1000
    ensures result >= n and (n == 1 or result >= n + 1)
""", """
def sum_of_divisors(n: int) -> int:
    return sum(d for d in range(1, n + 1) if n % d == 0)
""", """
    let s: int = 0
    let d: int = 1
    while d * d <= n:
        if n % d == 0:
            s = s + d
            if d * d != n:
                s = s + n // d
        d = d + 1
    return s
""", [(12,), (16,), (1,)], {"n": ("int", 1, 1000)}, "weak")

T("count_primes_upto", "arith",
  "Return how many prime numbers p satisfy p <= n (n >= 0; the answer is 0 for n < 2).", """
def count_primes_upto(n: int) -> int:
    requires 0 <= n <= 300
    ensures 0 <= result <= n // 2 + 1
    ensures n < 2 or result >= 1
""", """
def count_primes_upto(n: int) -> int:
    if n < 2:
        return 0
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, n + 1):
        if sieve[i]:
            for j in range(i * i, n + 1, i):
                sieve[j] = False
    return sum(sieve)
""", """
    let c: int = 0
    for k in range(2, n + 1):
        let prime: bool = True
        let d: int = 2
        while d * d <= k:
            if k % d == 0:
                prime = False
                break
            d = d + 1
        if prime:
            c = c + 1
    return c
""", [(10,), (2,), (100,)], {"n": ("int", 0, 300)}, "weak")

T("pow_mod", "arith",
  "Return (b raised to the power e) modulo m, as a value from 0 to m - 1. b may be negative, e >= 0 (b^0 = 1) and "
  "m >= 1 (when m == 1 the answer is 0).", """
def pow_mod(b: int, e: int, m: int) -> int:
    requires 0 <= e <= 200 and m >= 1
    ensures 0 <= result < m
""", """
def pow_mod(b: int, e: int, m: int) -> int:
    return pow(b, e, m)
""", """
    let r: int = 1 % m
    let x: int = b % m
    while e > 0:
        if e % 2 == 1:
            r = r * x % m
        x = x * x % m
        e = e // 2
    return r
""", [(3, 4, 7), (-2, 3, 5), (10, 0, 1)], {"b": ("int", -30, 30), "e": ("int", 0, 200), "m": ("int", 1, 50)},
  "weak")

T("lcm_upto", "arith",
  "Return the smallest positive integer that is divisible by every integer from 1 to n (n >= 1).", """
def lcm_upto(n: int) -> int:
    requires 1 <= n <= 20
    ensures result >= 1 and all([result % k == 0 for k in range(1, n + 1)])
""", """
from math import gcd


def lcm_upto(n: int) -> int:
    r = 1
    for k in range(2, n + 1):
        r = r * k // gcd(r, k)
    return r
""", """
    let r: int = 1
    for k in range(2, n + 1):
        let x: int = r
        let y: int = k
        while y != 0:
            let t: int = x % y
            x = y
            y = t
        r = r // x * k
    return r
""", [(4,), (10,), (1,)], {"n": ("int", 1, 20)}, "weak")

T("max_digit", "arith", "Return the largest decimal digit of n (n >= 0; max_digit(0) == 0).", """
def max_digit(n: int) -> int:
    requires n >= 0
    ensures 0 <= result <= 9 and result >= n % 10
""", """
def max_digit(n: int) -> int:
    return max(int(c) for c in str(n))
""", """
    let m: int = 0
    while n > 0:
        if n % 10 > m:
            m = n % 10
        n = n // 10
    return m
""", [(4725,), (100,), (0,)], {"n": ("int", 0, 999999)}, "weak")

T("josephus", "arith",
  "n people stand in a circle, numbered 1 to n. Starting from person 1, count k people around the circle (person 1 "
  "counts as 1) and eliminate the k-th; counting starts again at 1 with the next remaining person. Repeat until one "
  "person remains and return that person's number. For example josephus(5, 2) == 3 (the order of elimination is "
  "2, 4, 1, 5).", """
def josephus(n: int, k: int) -> int:
    requires 1 <= n <= 100 and 1 <= k <= 10
    ensures 1 <= result <= n
    ensures k != 1 or result == n
""", """
def josephus(n: int, k: int) -> int:
    people = list(range(1, n + 1))
    i = 0
    while len(people) > 1:
        i = (i + k - 1) % len(people)
        people.pop(i)
    return people[0]
""", """
    let r: int = 0
    for i in range(2, n + 1):
        r = (r + k) % i
    return r + 1
""", [(7, 3), (1, 4), (10, 1)], {"n": ("int", 1, 100), "k": ("int", 1, 10)}, "weak")

T("strip_factor", "arith",
  "Divide n by p as long as the result is divisible by p, and return what remains (n >= 1, p >= 2), "
  "e.g. strip_factor(72, 2) == 9 and strip_factor(10, 3) == 10.", """
def strip_factor(n: int, p: int) -> int:
    requires n >= 1 and p >= 2
    ensures result >= 1 and result % p != 0 and n % result == 0
""", """
def strip_factor(n: int, p: int) -> int:
    while n % p == 0:
        n //= p
    return n
""", """
    while n % p == 0:
        n = n // p
    return n
""", [(72, 2), (10, 3), (162, 3)], {"n": ("int", 1, 2000), "p": ("int", 2, 7)}, "weak")

T("bit_length", "arith",
  "Return the number of binary digits of n without leading zeros (n >= 0): bit_length(0) == 0, bit_length(1) == 1, "
  "bit_length(5) == 3 since 5 is 101 in binary.", """
def bit_length(n: int) -> int:
    requires n >= 0
    ensures 0 <= result <= n
    ensures (n == 0 and result == 0) or (n > 0 and result >= 1)
""", """
def bit_length(n: int) -> int:
    return len(bin(n)) - 2 if n else 0
""", """
    let c: int = 0
    while n > 0:
        n = n // 2
        c = c + 1
    return c
""", [(5,), (8,), (0,)], {"n": ("int", 0, 100000)}, "weak")

T("is_sum_of_two_squares", "arith",
  "Return True if n can be written as a * a + b * b with integers a >= 0 and b >= 0 (n >= 0; 0 = 0*0 + 0*0 and "
  "9 = 3*3 + 0*0 both count), False otherwise.", """
def is_sum_of_two_squares(n: int) -> bool:
    requires 0 <= n <= 5000
    ensures not result or n % 4 != 3
""", """
def is_sum_of_two_squares(n: int) -> bool:
    squares = {i * i for i in range(int(n ** 0.5) + 2)}
    return any(n - s in squares for s in squares if s <= n)
""", """
    let a: int = 0
    while a * a <= n:
        let b: int = 0
        while a * a + b * b <= n:
            if a * a + b * b == n:
                return True
            b = b + 1
        a = a + 1
    return False
""", [(13,), (21,), (9,)], {"n": ("int", 0, 5000)}, "weak")
