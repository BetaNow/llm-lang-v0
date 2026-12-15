"""Task bank: each task has a Veri signature with contracts, a reference solution
in Python AND in Veri, and tests (hand-written examples + random inputs filtered by
the preconditions). `python tasks.py` checks everything and writes data/tasks.json
(train / test split)."""
from __future__ import annotations

import json
import random
import re

import veri

TASKS = []


def T(name, cat, desc, header, py, body, examples, gen=None, spec=None):
    """spec: the author's intent for the specification contracts, "strong" (they pin down the result)
    or "weak" (some wrong results pass them). None for the 72 v0 tasks; the measured strength of every
    task comes from the wrong-output bank (mutants.py)."""
    TASKS.append(dict(name=name, cat=cat, desc=desc, header=header.strip("\n"), py=py.strip("\n"),
                      veri=header.strip("\n") + "\n" + body.strip("\n"), examples=examples, gen=gen or {},
                      spec=spec))


# ============================ arithmetic ====================================
T("abs_diff", "arith", "Return the absolute difference between a and b.", """
def abs_diff(a: int, b: int) -> int:
    ensures result >= 0
""", """
def abs_diff(a: int, b: int) -> int:
    return abs(a - b)
""", """
    if a > b:
        return a - b
    return b - a
""", [(3, 8), (-2, -7), (5, 5)])

T("max3", "arith", "Return the largest of the three integers a, b, c.", """
def max3(a: int, b: int, c: int) -> int:
    ensures result >= a and result >= b and result >= c
    ensures result == a or result == b or result == c
""", """
def max3(a: int, b: int, c: int) -> int:
    return max(a, b, c)
""", """
    let m: int = a
    if b > m:
        m = b
    if c > m:
        m = c
    return m
""", [(1, 5, 3), (-1, -5, -3), (7, 7, 2)])

T("clamp", "arith", "Clamp x into the interval [lo, hi]: return lo if x < lo, hi if x > hi, otherwise x.", """
def clamp(x: int, lo: int, hi: int) -> int:
    requires lo <= hi
    ensures lo <= result <= hi
""", """
def clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(x, hi))
""", """
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
""", [(5, 0, 10), (-3, 0, 10), (12, 0, 10)])

T("factorial", "arith", "Return n! (the factorial of n, with 0! = 1).", """
def factorial(n: int) -> int:
    requires 0 <= n <= 12
    ensures result >= 1
""", """
def factorial(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r
""", """
    let r: int = 1
    for i in range(2, n + 1):
        r = r * i
    return r
""", [(0,), (5,), (10,)], {"n": ("int", 0, 12)})

T("fib", "arith", "Return the n-th Fibonacci number, with fib(0) = 0 and fib(1) = 1.", """
def fib(n: int) -> int:
    requires 0 <= n <= 30
    ensures result >= 0
""", """
def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
""", """
    let a: int = 0
    let b: int = 1
    for i in range(n):
        let t: int = a + b
        a = b
        b = t
    return a
""", [(0,), (1,), (10,)], {"n": ("int", 0, 30)})

T("gcd", "arith", "Return the greatest common divisor of a and b.", """
def gcd(a: int, b: int) -> int:
    requires a >= 0 and b >= 0 and a + b > 0
    ensures result > 0 and a % result == 0 and b % result == 0
""", """
def gcd(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a
""", """
    while b != 0:
        let t: int = a % b
        a = b
        b = t
    return a
""", [(12, 18), (7, 0), (17, 5)], {"a": ("int", 0, 60), "b": ("int", 0, 60)})

T("power", "arith", "Return base raised to the power exp.", """
def power(base: int, exp: int) -> int:
    requires 0 <= exp <= 10
""", """
def power(base: int, exp: int) -> int:
    return base ** exp
""", """
    let r: int = 1
    for i in range(exp):
        r = r * base
    return r
""", [(2, 10), (-3, 3), (5, 0)], {"base": ("int", -9, 9), "exp": ("int", 0, 10)})

T("digit_sum", "arith", "Return the sum of the decimal digits of n.", """
def digit_sum(n: int) -> int:
    requires n >= 0
    ensures result >= 0
""", """
def digit_sum(n: int) -> int:
    return sum(int(d) for d in str(n))
""", """
    let s: int = 0
    while n > 0:
        s = s + n % 10
        n = n // 10
    return s
""", [(0,), (1234,), (909,)], {"n": ("int", 0, 99999)})

T("count_digits", "arith", "Return the number of decimal digits of n (0 has one digit).", """
def count_digits(n: int) -> int:
    requires n >= 0
    ensures result >= 1
""", """
def count_digits(n: int) -> int:
    return len(str(n))
""", """
    let c: int = 1
    while n >= 10:
        n = n // 10
        c = c + 1
    return c
""", [(0,), (9,), (12345,)], {"n": ("int", 0, 999999)})

T("is_prime", "arith", "Return True if n is a prime number, False otherwise.", """
def is_prime(n: int) -> bool:
    requires n >= 0
""", """
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True
""", """
    if n < 2:
        return False
    let d: int = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d = d + 1
    return True
""", [(1,), (2,), (15,), (97,)], {"n": ("int", 0, 200)})

T("reverse_number", "arith", "Return the number obtained by reversing the decimal digits of n (e.g. 1230 -> 321).", """
def reverse_number(n: int) -> int:
    requires n >= 0
    ensures result >= 0
""", """
def reverse_number(n: int) -> int:
    return int(str(n)[::-1])
""", """
    let r: int = 0
    while n > 0:
        r = r * 10 + n % 10
        n = n // 10
    return r
""", [(123,), (1200,), (0,)], {"n": ("int", 0, 99999)})

T("sum_to", "arith", "Return the sum 1 + 2 + ... + n (0 when n is 0).", """
def sum_to(n: int) -> int:
    requires n >= 0
    ensures result == n * (n + 1) // 2
""", """
def sum_to(n: int) -> int:
    return n * (n + 1) // 2
""", """
    let s: int = 0
    for i in range(1, n + 1):
        s = s + i
    return s
""", [(0,), (4,), (100,)], {"n": ("int", 0, 500)})

T("collatz_steps", "arith", "Return how many steps of the Collatz process (n -> n/2 if n is even, else 3n+1) are needed to reach 1.", """
def collatz_steps(n: int) -> int:
    requires 1 <= n <= 1000
    ensures result >= 0
""", """
def collatz_steps(n: int) -> int:
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps
""", """
    let steps: int = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps = steps + 1
    return steps
""", [(1,), (6,), (27,)], {"n": ("int", 1, 1000)})

T("int_sqrt", "arith", "Return the integer square root of n: the largest r such that r * r <= n.", """
def int_sqrt(n: int) -> int:
    requires n >= 0
    ensures result >= 0 and result * result <= n and (result + 1) * (result + 1) > n
""", """
def int_sqrt(n: int) -> int:
    r = 0
    while (r + 1) * (r + 1) <= n:
        r += 1
    return r
""", """
    let r: int = 0
    while (r + 1) * (r + 1) <= n:
        r = r + 1
    return r
""", [(0,), (15,), (16,), (99,)], {"n": ("int", 0, 2000)})

T("lcm", "arith", "Return the least common multiple of a and b.", """
def lcm(a: int, b: int) -> int:
    requires a > 0 and b > 0
    ensures result > 0 and result % a == 0 and result % b == 0
""", """
def lcm(a: int, b: int) -> int:
    x, y = a, b
    while y:
        x, y = y, x % y
    return a * b // x
""", """
    let m: int = a
    while m % b != 0:
        m = m + a
    return m
""", [(4, 6), (3, 5), (7, 7)], {"a": ("int", 1, 30), "b": ("int", 1, 30)})

T("sign", "arith", "Return -1 if x is negative, 0 if x is zero, 1 if x is positive.", """
def sign(x: int) -> int:
    ensures result in [-1, 0, 1]
""", """
def sign(x: int) -> int:
    return (x > 0) - (x < 0)
""", """
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0
""", [(-5,), (0,), (3,)])

T("count_divisors", "arith", "Return the number of positive divisors of n.", """
def count_divisors(n: int) -> int:
    requires n >= 1
    ensures 1 <= result <= n
""", """
def count_divisors(n: int) -> int:
    return sum(1 for d in range(1, n + 1) if n % d == 0)
""", """
    let c: int = 0
    for d in range(1, n + 1):
        if n % d == 0:
            c = c + 1
    return c
""", [(1,), (12,), (13,)], {"n": ("int", 1, 300)})

T("sum_of_squares", "arith", "Return 1*1 + 2*2 + ... + n*n (0 when n is 0).", """
def sum_of_squares(n: int) -> int:
    requires 0 <= n <= 1000
    ensures result >= 0
""", """
def sum_of_squares(n: int) -> int:
    return sum(i * i for i in range(1, n + 1))
""", """
    let s: int = 0
    for i in range(1, n + 1):
        s = s + i * i
    return s
""", [(0,), (3,), (10,)], {"n": ("int", 0, 200)})

T("binary_ones", "arith", "Return the number of 1 bits in the binary representation of n.", """
def binary_ones(n: int) -> int:
    requires n >= 0
    ensures result >= 0
""", """
def binary_ones(n: int) -> int:
    return bin(n).count("1")
""", """
    let c: int = 0
    while n > 0:
        c = c + n % 2
        n = n // 2
    return c
""", [(0,), (7,), (8,), (255,)], {"n": ("int", 0, 5000)})

T("is_perfect", "arith", "Return True if n equals the sum of its proper divisors (divisors smaller than n), e.g. 6 = 1 + 2 + 3.", """
def is_perfect(n: int) -> bool:
    requires n >= 1
""", """
def is_perfect(n: int) -> bool:
    return sum(d for d in range(1, n) if n % d == 0) == n
""", """
    let s: int = 0
    for d in range(1, n):
        if n % d == 0:
            s = s + d
    return s == n
""", [(6,), (28,), (12,), (1,)], {"n": ("int", 1, 500)})

# ============================ conditions ====================================
T("is_leap", "cond", "Return True if year is a leap year in the Gregorian calendar.", """
def is_leap(year: int) -> bool:
    requires year > 0
""", """
def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
""", """
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
""", [(2000,), (1900,), (2024,), (2023,)], {"year": ("int", 1, 3000)})

T("fizzbuzz_code", "cond", "Return 3 if n is divisible by both 3 and 5, 2 if only by 5, 1 if only by 3, and 0 otherwise.", """
def fizzbuzz_code(n: int) -> int:
    requires n >= 1
    ensures 0 <= result <= 3
""", """
def fizzbuzz_code(n: int) -> int:
    if n % 15 == 0:
        return 3
    if n % 5 == 0:
        return 2
    if n % 3 == 0:
        return 1
    return 0
""", """
    if n % 15 == 0:
        return 3
    if n % 5 == 0:
        return 2
    if n % 3 == 0:
        return 1
    return 0
""", [(15,), (10,), (9,), (7,)], {"n": ("int", 1, 100)})

T("days_in_month", "cond", "Return the number of days in month m (1 = January ... 12 = December); leap tells whether the year is a leap year.", """
def days_in_month(m: int, leap: bool) -> int:
    requires 1 <= m <= 12
    ensures 28 <= result <= 31
""", """
def days_in_month(m: int, leap: bool) -> int:
    if m == 2:
        return 29 if leap else 28
    if m in (4, 6, 9, 11):
        return 30
    return 31
""", """
    if m == 2:
        if leap:
            return 29
        return 28
    if m in [4, 6, 9, 11]:
        return 30
    return 31
""", [(2, True), (2, False), (4, False), (12, True)], {"m": ("int", 1, 12)})

T("median3", "cond", "Return the median (middle value) of the three integers a, b, c.", """
def median3(a: int, b: int, c: int) -> int:
    ensures result == a or result == b or result == c
""", """
def median3(a: int, b: int, c: int) -> int:
    return sorted([a, b, c])[1]
""", """
    if (a <= b and b <= c) or (c <= b and b <= a):
        return b
    if (b <= a and a <= c) or (c <= a and a <= b):
        return a
    return c
""", [(1, 2, 3), (3, 1, 2), (5, 5, 1)])

T("quadrant", "cond", "Return the quadrant (1, 2, 3 or 4) of the point (x, y): 1 for x>0,y>0; 2 for x<0,y>0; 3 for x<0,y<0; 4 for x>0,y<0.", """
def quadrant(x: int, y: int) -> int:
    requires x != 0 and y != 0
    ensures 1 <= result <= 4
""", """
def quadrant(x: int, y: int) -> int:
    if x > 0:
        return 1 if y > 0 else 4
    return 2 if y > 0 else 3
""", """
    if x > 0 and y > 0:
        return 1
    if x < 0 and y > 0:
        return 2
    if x < 0 and y < 0:
        return 3
    return 4
""", [(1, 1), (-2, 3), (-1, -1), (4, -4)])

T("grade", "cond", "Convert a score from 0 to 100 into a grade: 4 if score >= 90, 3 if >= 80, 2 if >= 70, 1 if >= 60, else 0.", """
def grade(score: int) -> int:
    requires 0 <= score <= 100
    ensures 0 <= result <= 4
""", """
def grade(score: int) -> int:
    for g, t in ((4, 90), (3, 80), (2, 70), (1, 60)):
        if score >= t:
            return g
    return 0
""", """
    if score >= 90:
        return 4
    if score >= 80:
        return 3
    if score >= 70:
        return 2
    if score >= 60:
        return 1
    return 0
""", [(95,), (80,), (61,), (12,)], {"score": ("int", 0, 100)})

T("triangle_kind", "cond", "Given three side lengths, return 0 if they cannot form a triangle (some side >= sum of the other two), 3 if all sides are equal, 2 if exactly two are equal, 1 otherwise.", """
def triangle_kind(a: int, b: int, c: int) -> int:
    requires a > 0 and b > 0 and c > 0
    ensures 0 <= result <= 3
""", """
def triangle_kind(a: int, b: int, c: int) -> int:
    if a >= b + c or b >= a + c or c >= a + b:
        return 0
    if a == b == c:
        return 3
    if a == b or b == c or a == c:
        return 2
    return 1
""", """
    if a >= b + c or b >= a + c or c >= a + b:
        return 0
    if a == b and b == c:
        return 3
    if a == b or b == c or a == c:
        return 2
    return 1
""", [(3, 3, 3), (3, 3, 5), (3, 4, 5), (1, 2, 3)], {"a": ("int", 1, 8), "b": ("int", 1, 8), "c": ("int", 1, 8)})

T("tax", "cond", "Compute an income tax: 0% on the first 10000, 20% on the part between 10000 and 40000, 40% on the part above 40000. Round down (integer division).", """
def tax(income: int) -> int:
    requires income >= 0
    ensures 0 <= result <= income
""", """
def tax(income: int) -> int:
    t = 0
    if income > 40000:
        t += (income - 40000) * 40
        income = 40000
    if income > 10000:
        t += (income - 10000) * 20
    return t // 100
""", """
    let t: int = 0
    let rest: int = income
    if rest > 40000:
        t = t + (rest - 40000) * 40
        rest = 40000
    if rest > 10000:
        t = t + (rest - 10000) * 20
    return t // 100
""", [(5000,), (20000,), (50000,)], {"income": ("int", 0, 100000)})

T("same_sign", "cond", "Return True if a and b are both strictly positive or both strictly negative.", """
def same_sign(a: int, b: int) -> bool:
""", """
def same_sign(a: int, b: int) -> bool:
    return (a > 0 and b > 0) or (a < 0 and b < 0)
""", """
    return (a > 0 and b > 0) or (a < 0 and b < 0)
""", [(3, 4), (-1, -9), (0, 5), (-2, 2)])

T("ticket_price", "cond", "Return a ticket price: 0 for age < 3, 5 for age < 12, 12 for age >= 65, 10 otherwise; students (student = True) aged 12 to 25 inclusive pay 7.", """
def ticket_price(age: int, student: bool) -> int:
    requires 0 <= age <= 120
    ensures 0 <= result <= 12
""", """
def ticket_price(age: int, student: bool) -> int:
    if age < 3:
        return 0
    if age < 12:
        return 5
    if student and age <= 25:
        return 7
    if age >= 65:
        return 12
    return 10
""", """
    if age < 3:
        return 0
    if age < 12:
        return 5
    if student and age <= 25:
        return 7
    if age >= 65:
        return 12
    return 10
""", [(2, False), (8, True), (20, True), (20, False), (70, False)], {"age": ("int", 0, 120)})

# ============================ lists =========================================
L = lambda lo=0, hi=8, a=-20, b=20, s=False: ("list", lo, hi, a, b, s)

T("sum_list", "list", "Return the sum of the elements of xs (0 for an empty list).", """
def sum_list(xs: list[int]) -> int:
""", """
def sum_list(xs: list[int]) -> int:
    return sum(xs)
""", """
    let s: int = 0
    for x in xs:
        s = s + x
    return s
""", [([1, 2, 3],), ([],), ([-4, 4, 5],)])

T("max_of", "list", "Return the largest element of the non-empty list xs.", """
def max_of(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures result in xs
    ensures all(x <= result for x in xs)
""", """
def max_of(xs: list[int]) -> int:
    return max(xs)
""", """
    let m: int = xs[0]
    for x in xs:
        if x > m:
            m = x
    return m
""", [([3, 9, 2],), ([-5],), ([-3, -1, -7],)], {"xs": L(1)})

T("min_index", "list", "Return the index of the smallest element of the non-empty list xs (the first one if there are ties).", """
def min_index(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures 0 <= result < len(xs)
    ensures all(xs[result] <= x for x in xs)
""", """
def min_index(xs: list[int]) -> int:
    return xs.index(min(xs))
""", """
    let best: int = 0
    for i in range(1, len(xs)):
        if xs[i] < xs[best]:
            best = i
    return best
""", [([4, 2, 7, 2],), ([5],), ([9, 8, 7],)], {"xs": L(1)})

T("count_occ", "list", "Return how many times v appears in xs.", """
def count_occ(xs: list[int], v: int) -> int:
    ensures 0 <= result <= len(xs)
""", """
def count_occ(xs: list[int], v: int) -> int:
    return xs.count(v)
""", """
    let c: int = 0
    for x in xs:
        if x == v:
            c = c + 1
    return c
""", [([1, 2, 1, 1], 1), ([], 3), ([4, 5], 6)], {"xs": L(0, 8, 0, 4), "v": ("int", 0, 4)})

T("reverse_list", "list", "Return a new list with the elements of xs in reverse order.", """
def reverse_list(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
""", """
def reverse_list(xs: list[int]) -> list[int]:
    return xs[::-1]
""", """
    let r: list[int] = []
    let i: int = len(xs) - 1
    while i >= 0:
        r.append(xs[i])
        i = i - 1
    return r
""", [([1, 2, 3],), ([],), ([5],)])

T("is_sorted", "list", "Return True if xs is sorted in non-decreasing order.", """
def is_sorted(xs: list[int]) -> bool:
""", """
def is_sorted(xs: list[int]) -> bool:
    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
""", """
    for i in range(len(xs) - 1):
        if xs[i] > xs[i + 1]:
            return False
    return True
""", [([1, 2, 2, 5],), ([3, 1],), ([],)], {"xs": L(0, 5, 0, 6)})

T("sort_desc", "list", "Return the elements of xs sorted from largest to smallest.", """
def sort_desc(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
    ensures all(result[i] >= result[i + 1] for i in range(len(result) - 1))
""", """
def sort_desc(xs: list[int]) -> list[int]:
    return sorted(xs, reverse=True)
""", """
    return reversed(sorted(xs))
""", [([3, 1, 2],), ([],), ([5, 5, -1],)])

T("remove_value", "list", "Return a copy of xs with every occurrence of v removed.", """
def remove_value(xs: list[int], v: int) -> list[int]:
    ensures v not in result
    ensures len(result) <= len(xs)
""", """
def remove_value(xs: list[int], v: int) -> list[int]:
    return [x for x in xs if x != v]
""", """
    return [x for x in xs if x != v]
""", [([1, 2, 1, 3], 1), ([], 0), ([4, 4], 4)], {"xs": L(0, 8, 0, 4), "v": ("int", 0, 4)})

T("cumulative_sum", "list", "Return the list of prefix sums: result[i] = xs[0] + ... + xs[i].", """
def cumulative_sum(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
""", """
def cumulative_sum(xs: list[int]) -> list[int]:
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out
""", """
    let out: list[int] = []
    let s: int = 0
    for x in xs:
        s = s + x
        out.append(s)
    return out
""", [([1, 2, 3],), ([],), ([5, -5, 2],)])

T("pairwise_diff", "list", "Return the list of differences between consecutive elements: result[i] = xs[i+1] - xs[i].", """
def pairwise_diff(xs: list[int]) -> list[int]:
    ensures len(result) == max(len(xs) - 1, 0)
""", """
def pairwise_diff(xs: list[int]) -> list[int]:
    return [b - a for a, b in zip(xs, xs[1:])]
""", """
    let out: list[int] = []
    for i in range(len(xs) - 1):
        out.append(xs[i + 1] - xs[i])
    return out
""", [([1, 4, 9],), ([],), ([7],)])

T("second_largest", "list", "Return the second largest element of xs, counting duplicates (for [5, 5, 1] the answer is 5).", """
def second_largest(xs: list[int]) -> int:
    requires len(xs) >= 2
    ensures result in xs
""", """
def second_largest(xs: list[int]) -> int:
    return sorted(xs)[-2]
""", """
    let s: list[int] = sorted(xs)
    return s[len(s) - 2]
""", [([1, 3, 2],), ([5, 5, 1],), ([-1, -2],)], {"xs": L(2)})

T("dedupe", "list", "Return xs without duplicates, keeping the first occurrence of each value in its original order.", """
def dedupe(xs: list[int]) -> list[int]:
    ensures len(result) <= len(xs)
    ensures all(x in result for x in xs)
""", """
def dedupe(xs: list[int]) -> list[int]:
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out
""", """
    let out: list[int] = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out
""", [([1, 2, 1, 3, 2],), ([],), ([4, 4, 4],)], {"xs": L(0, 8, 0, 5)})

T("filter_positive", "list", "Return the strictly positive elements of xs, in order.", """
def filter_positive(xs: list[int]) -> list[int]:
    ensures all(x > 0 for x in result)
""", """
def filter_positive(xs: list[int]) -> list[int]:
    return [x for x in xs if x > 0]
""", """
    return [x for x in xs if x > 0]
""", [([1, -2, 0, 3],), ([],), ([-1],)])

T("count_greater", "list", "Return how many elements of xs are strictly greater than t.", """
def count_greater(xs: list[int], t: int) -> int:
    ensures 0 <= result <= len(xs)
""", """
def count_greater(xs: list[int], t: int) -> int:
    return sum(1 for x in xs if x > t)
""", """
    let c: int = 0
    for x in xs:
        if x > t:
            c = c + 1
    return c
""", [([1, 5, 3], 2), ([], 0), ([2, 2], 2)])

T("index_of", "list", "Return the index of the first occurrence of v in xs, or -1 if v is not in xs.", """
def index_of(xs: list[int], v: int) -> int:
    ensures -1 <= result < len(xs)
    ensures result == -1 or xs[result] == v
""", """
def index_of(xs: list[int], v: int) -> int:
    return xs.index(v) if v in xs else -1
""", """
    for i in range(len(xs)):
        if xs[i] == v:
            return i
    return -1
""", [([5, 3, 5], 5), ([1, 2], 9), ([], 0)], {"xs": L(0, 8, 0, 5), "v": ("int", 0, 5)})

T("rotate_left", "list", "Rotate xs to the left by k positions (k may be larger than the length), e.g. [1,2,3,4] with k=1 gives [2,3,4,1].", """
def rotate_left(xs: list[int], k: int) -> list[int]:
    requires k >= 0
    ensures len(result) == len(xs)
""", """
def rotate_left(xs: list[int], k: int) -> list[int]:
    if not xs:
        return []
    k %= len(xs)
    return xs[k:] + xs[:k]
""", """
    if len(xs) == 0:
        return []
    let s: int = k % len(xs)
    return xs[s:] + xs[:s]
""", [([1, 2, 3, 4], 1), ([1, 2, 3], 5), ([], 2)], {"k": ("int", 0, 12)})

T("merge_sorted", "list", "Merge two lists that are each sorted in non-decreasing order into one sorted list.", """
def merge_sorted(xs: list[int], ys: list[int]) -> list[int]:
    requires all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    requires all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1))
    ensures len(result) == len(xs) + len(ys)
    ensures all(result[i] <= result[i + 1] for i in range(len(result) - 1))
""", """
def merge_sorted(xs: list[int], ys: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(xs) and j < len(ys):
        if xs[i] <= ys[j]:
            out.append(xs[i]); i += 1
        else:
            out.append(ys[j]); j += 1
    return out + xs[i:] + ys[j:]
""", """
    let i: int = 0
    let j: int = 0
    let out: list[int] = []
    while i < len(xs) and j < len(ys):
        if xs[i] <= ys[j]:
            out.append(xs[i])
            i = i + 1
        else:
            out.append(ys[j])
            j = j + 1
    return out + xs[i:] + ys[j:]
""", [([1, 4, 6], [2, 3, 7]), ([], [1, 2]), ([5], [])], {"xs": L(s=True), "ys": L(s=True)})

T("dot_product", "list", "Return the dot product of xs and ys (sum of xs[i] * ys[i]); both lists have the same length.", """
def dot_product(xs: list[int], ys: list[int]) -> int:
    requires len(xs) == len(ys)
""", """
def dot_product(xs: list[int], ys: list[int]) -> int:
    return sum(a * b for a, b in zip(xs, ys))
""", """
    let s: int = 0
    for i in range(len(xs)):
        s = s + xs[i] * ys[i]
    return s
""", [([1, 2, 3], [4, 5, 6]), ([], []), ([-1], [7])], {"xs": L(0, 4), "ys": L(0, 4)})

T("elementwise_max", "list", "Return the list whose i-th element is the larger of xs[i] and ys[i]; both lists have the same length.", """
def elementwise_max(xs: list[int], ys: list[int]) -> list[int]:
    requires len(xs) == len(ys)
    ensures len(result) == len(xs)
""", """
def elementwise_max(xs: list[int], ys: list[int]) -> list[int]:
    return [max(a, b) for a, b in zip(xs, ys)]
""", """
    let out: list[int] = []
    for i in range(len(xs)):
        out.append(max(xs[i], ys[i]))
    return out
""", [([1, 5, 3], [4, 2, 3]), ([], [])], {"xs": L(0, 4), "ys": L(0, 4)})

T("running_max", "list", "Return the list of running maxima: result[i] = max(xs[0], ..., xs[i]).", """
def running_max(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
""", """
def running_max(xs: list[int]) -> list[int]:
    out = []
    for x in xs:
        out.append(x if not out or x > out[-1] else out[-1])
    return out
""", """
    let out: list[int] = []
    for i in range(len(xs)):
        if i == 0 or xs[i] > out[i - 1]:
            out.append(xs[i])
        else:
            out.append(out[i - 1])
    return out
""", [([1, 3, 2, 5],), ([],), ([-2, -5],)])

T("longest_increasing_run", "list", "Return the length of the longest contiguous strictly increasing run in xs (0 for an empty list).", """
def longest_increasing_run(xs: list[int]) -> int:
    ensures 0 <= result <= len(xs)
    ensures len(xs) == 0 or result >= 1
""", """
def longest_increasing_run(xs: list[int]) -> int:
    if not xs:
        return 0
    best = cur = 1
    for i in range(1, len(xs)):
        cur = cur + 1 if xs[i] > xs[i - 1] else 1
        best = max(best, cur)
    return best
""", """
    if len(xs) == 0:
        return 0
    let best: int = 1
    let cur: int = 1
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            cur = cur + 1
        else:
            cur = 1
        best = max(best, cur)
    return best
""", [([1, 2, 0, 3, 4, 5],), ([],), ([3, 3],)], {"xs": L(0, 8, 0, 6)})

T("count_evens", "list", "Return how many elements of xs are even.", """
def count_evens(xs: list[int]) -> int:
    ensures 0 <= result <= len(xs)
""", """
def count_evens(xs: list[int]) -> int:
    return sum(1 for x in xs if x % 2 == 0)
""", """
    let c: int = 0
    for x in xs:
        if x % 2 == 0:
            c = c + 1
    return c
""", [([1, 2, 4],), ([],), ([-3, -4],)])

T("sum_even_positions", "list", "Return the sum of the elements at even indexes (0, 2, 4, ...).", """
def sum_even_positions(xs: list[int]) -> int:
""", """
def sum_even_positions(xs: list[int]) -> int:
    return sum(xs[::2])
""", """
    let s: int = 0
    let i: int = 0
    while i < len(xs):
        s = s + xs[i]
        i = i + 2
    return s
""", [([1, 2, 3, 4, 5],), ([],), ([7, 1],)])

T("alternating_sum", "list", "Return xs[0] - xs[1] + xs[2] - xs[3] + ... (0 for an empty list).", """
def alternating_sum(xs: list[int]) -> int:
""", """
def alternating_sum(xs: list[int]) -> int:
    return sum(x if i % 2 == 0 else -x for i, x in enumerate(xs))
""", """
    let s: int = 0
    for i in range(len(xs)):
        if i % 2 == 0:
            s = s + xs[i]
        else:
            s = s - xs[i]
    return s
""", [([1, 2, 3],), ([],), ([5, 10],)])

T("take_while_positive", "list", "Return the longest prefix of xs whose elements are all strictly positive.", """
def take_while_positive(xs: list[int]) -> list[int]:
    ensures len(result) <= len(xs)
    ensures all(x > 0 for x in result)
""", """
def take_while_positive(xs: list[int]) -> list[int]:
    out = []
    for x in xs:
        if x <= 0:
            break
        out.append(x)
    return out
""", """
    let n: int = 0
    while n < len(xs) and xs[n] > 0:
        n = n + 1
    return xs[:n]
""", [([3, 1, -2, 5],), ([],), ([-1, 2],)])

T("interleave", "list", "Interleave two lists of the same length: [xs[0], ys[0], xs[1], ys[1], ...].", """
def interleave(xs: list[int], ys: list[int]) -> list[int]:
    requires len(xs) == len(ys)
    ensures len(result) == 2 * len(xs)
""", """
def interleave(xs: list[int], ys: list[int]) -> list[int]:
    out = []
    for a, b in zip(xs, ys):
        out += [a, b]
    return out
""", """
    let out: list[int] = []
    for i in range(len(xs)):
        out.append(xs[i])
        out.append(ys[i])
    return out
""", [([1, 2], [8, 9]), ([], [])], {"xs": L(0, 4), "ys": L(0, 4)})

T("binary_search", "list", "xs is sorted in non-decreasing order. Return an index i such that xs[i] == v, or -1 if v is not in xs.", """
def binary_search(xs: list[int], v: int) -> int:
    requires all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    ensures -1 <= result < len(xs)
    ensures result == -1 or xs[result] == v
    ensures result != -1 or v not in xs
""", """
def binary_search(xs: list[int], v: int) -> int:
    lo, hi = 0, len(xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] == v:
            return mid
        if xs[mid] < v:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""", """
    let lo: int = 0
    let hi: int = len(xs) - 1
    while lo <= hi:
        let mid: int = (lo + hi) // 2
        if xs[mid] == v:
            return mid
        if xs[mid] < v:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""", [([1, 3, 5, 7], 5), ([1, 3], 2), ([], 4)], {"xs": L(0, 8, 0, 10, True), "v": ("int", 0, 10)})

T("squares", "list", "Return the list [0*0, 1*1, ..., (n-1)*(n-1)].", """
def squares(n: int) -> list[int]:
    requires 0 <= n <= 100
    ensures len(result) == n
""", """
def squares(n: int) -> list[int]:
    return [i * i for i in range(n)]
""", """
    return [i * i for i in range(n)]
""", [(0,), (4,)], {"n": ("int", 0, 12)})

T("count_inversions", "list", "Return the number of pairs (i, j) with i < j and xs[i] > xs[j].", """
def count_inversions(xs: list[int]) -> int:
    ensures result >= 0
""", """
def count_inversions(xs: list[int]) -> int:
    return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] > xs[j])
""", """
    let c: int = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] > xs[j]:
                c = c + 1
    return c
""", [([2, 1, 3],), ([3, 2, 1],), ([],)])

T("max_subarray_sum", "list", "Return the largest sum of a non-empty contiguous sublist of xs.", """
def max_subarray_sum(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures result >= max(xs)
""", """
def max_subarray_sum(xs: list[int]) -> int:
    best = cur = xs[0]
    for x in xs[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
""", """
    let best: int = xs[0]
    let cur: int = xs[0]
    for x in xs[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
""", [([-2, 1, -3, 4, -1, 2, 1, -5, 4],), ([-3, -1],), ([5],)], {"xs": L(1)})

T("is_palindrome_list", "list", "Return True if xs reads the same forwards and backwards.", """
def is_palindrome_list(xs: list[int]) -> bool:
""", """
def is_palindrome_list(xs: list[int]) -> bool:
    return xs == xs[::-1]
""", """
    let n: int = len(xs)
    for i in range(n // 2):
        if xs[i] != xs[n - 1 - i]:
            return False
    return True
""", [([1, 2, 1],), ([1, 2],), ([],)], {"xs": L(0, 5, 0, 2)})

T("max_frequency", "list", "Return how many times the most frequent value appears in the non-empty list xs.", """
def max_frequency(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures 1 <= result <= len(xs)
""", """
def max_frequency(xs: list[int]) -> int:
    return max(xs.count(x) for x in xs)
""", """
    let best: int = 0
    for x in xs:
        let c: int = 0
        for y in xs:
            if y == x:
                c = c + 1
        best = max(best, c)
    return best
""", [([1, 2, 2, 3],), ([7],), ([4, 4, 4, 1],)], {"xs": L(1, 8, 0, 4)})

T("two_sum_exists", "list", "Return True if there are two different positions i < j with xs[i] + xs[j] == t.", """
def two_sum_exists(xs: list[int], t: int) -> bool:
""", """
def two_sum_exists(xs: list[int], t: int) -> bool:
    return any(xs[i] + xs[j] == t for i in range(len(xs)) for j in range(i + 1, len(xs)))
""", """
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == t:
                return True
    return False
""", [([1, 4, 6], 10), ([5], 10), ([5, 5], 10), ([1, 2], 4)], {"xs": L(0, 6, 0, 8), "t": ("int", 0, 14)})

T("window_sums", "list", "Return the sums of all contiguous windows of length k: result[i] = xs[i] + ... + xs[i+k-1].", """
def window_sums(xs: list[int], k: int) -> list[int]:
    requires k >= 1
    ensures len(result) == max(len(xs) - k + 1, 0)
""", """
def window_sums(xs: list[int], k: int) -> list[int]:
    return [sum(xs[i:i + k]) for i in range(len(xs) - k + 1)]
""", """
    let out: list[int] = []
    for i in range(len(xs) - k + 1):
        out.append(sum(xs[i:i + k]))
    return out
""", [([1, 2, 3, 4], 2), ([1, 2], 3), ([5], 1)], {"k": ("int", 1, 4)})

T("count_peaks", "list", "Return how many interior elements are strictly greater than both of their neighbours.", """
def count_peaks(xs: list[int]) -> int:
    ensures result >= 0
""", """
def count_peaks(xs: list[int]) -> int:
    return sum(1 for i in range(1, len(xs) - 1) if xs[i - 1] < xs[i] > xs[i + 1])
""", """
    let c: int = 0
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i - 1] and xs[i] > xs[i + 1]:
            c = c + 1
    return c
""", [([1, 3, 2, 4, 1],), ([1, 2],), ([2, 2, 2],)], {"xs": L(0, 8, 0, 5)})

T("nth_smallest", "list", "Return the k-th smallest element of xs, counting from 0 and counting duplicates.", """
def nth_smallest(xs: list[int], k: int) -> int:
    requires 0 <= k < len(xs)
    ensures result in xs
""", """
def nth_smallest(xs: list[int], k: int) -> int:
    return sorted(xs)[k]
""", """
    return sorted(xs)[k]
""", [([5, 1, 4], 0), ([5, 1, 4], 2), ([2, 2, 1], 1)], {"xs": L(1), "k": ("int", 0, 7)})

T("gcd_list", "list", "Return the greatest common divisor of all the (strictly positive) elements of the non-empty list xs.", """
def gcd_list(xs: list[int]) -> int:
    requires len(xs) > 0 and all(x > 0 for x in xs)
    ensures result >= 1 and all(x % result == 0 for x in xs)
""", """
def gcd_list(xs: list[int]) -> int:
    import math
    g = 0
    for x in xs:
        g = math.gcd(g, x)
    return g
""", """
    let g: int = xs[0]
    for x in xs:
        let a: int = g
        let b: int = x
        while b != 0:
            let t: int = a % b
            a = b
            b = t
        g = a
    return g
""", [([12, 18, 24],), ([7],), ([5, 9],)], {"xs": L(1, 5, 1, 60)})

T("digits_of", "list", "Return the list of decimal digits of n, most significant first (0 gives [0]).", """
def digits_of(n: int) -> list[int]:
    requires n >= 0
    ensures len(result) >= 1
    ensures all(0 <= d <= 9 for d in result)
""", """
def digits_of(n: int) -> list[int]:
    return [int(c) for c in str(n)]
""", """
    if n == 0:
        return [0]
    let out: list[int] = []
    while n > 0:
        out = [n % 10] + out
        n = n // 10
    return out
""", [(0,), (1203,), (7,)], {"n": ("int", 0, 99999)})

T("is_permutation", "list", "Return True if ys contains exactly the same elements as xs (same counts), possibly in another order.", """
def is_permutation(xs: list[int], ys: list[int]) -> bool:
""", """
def is_permutation(xs: list[int], ys: list[int]) -> bool:
    return sorted(xs) == sorted(ys)
""", """
    return sorted(xs) == sorted(ys)
""", [([1, 2, 3], [3, 1, 2]), ([1, 1], [1]), ([], [])], {"xs": L(0, 4, 0, 3), "ys": L(0, 4, 0, 3)})

T("clamp_all", "list", "Return a copy of xs where every element is clamped into [lo, hi].", """
def clamp_all(xs: list[int], lo: int, hi: int) -> list[int]:
    requires lo <= hi
    ensures len(result) == len(xs)
    ensures all(lo <= x <= hi for x in result)
""", """
def clamp_all(xs: list[int], lo: int, hi: int) -> list[int]:
    return [max(lo, min(x, hi)) for x in xs]
""", """
    return [max(lo, min(x, hi)) for x in xs]
""", [([-5, 3, 12], 0, 10), ([], 1, 2)], {"lo": ("int", -10, 5), "hi": ("int", 0, 15)})

T("max_profit", "list", "prices[i] is a stock price on day i. Return the best profit from buying on one day and selling on a later day, or 0 if no profit is possible.", """
def max_profit(prices: list[int]) -> int:
    ensures result >= 0
""", """
def max_profit(prices: list[int]) -> int:
    best, lo = 0, None
    for p in prices:
        if lo is not None:
            best = max(best, p - lo)
        lo = p if lo is None else min(lo, p)
    return best
""", """
    let best: int = 0
    for i in range(len(prices)):
        for j in range(i + 1, len(prices)):
            best = max(best, prices[j] - prices[i])
    return best
""", [([7, 1, 5, 3, 6, 4],), ([7, 6, 4],), ([],)], {"prices": L(0, 8, 1, 20)})

T("last_index_of", "list", "Return the index of the last occurrence of v in xs, or -1 if v is not in xs.", """
def last_index_of(xs: list[int], v: int) -> int:
    ensures -1 <= result < len(xs)
    ensures result == -1 or xs[result] == v
""", """
def last_index_of(xs: list[int], v: int) -> int:
    for i in range(len(xs) - 1, -1, -1):
        if xs[i] == v:
            return i
    return -1
""", """
    let i: int = len(xs) - 1
    while i >= 0:
        if xs[i] == v:
            return i
        i = i - 1
    return -1
""", [([5, 3, 5], 5), ([1, 2], 9), ([], 0)], {"xs": L(0, 8, 0, 5), "v": ("int", 0, 5)})

# ============================ v1 additions ==================================
# New tasks are appended AFTER the 72 v0 tasks: test inputs come from one seeded random stream, so the
# v0 tasks keep exactly the same tests.
import tasks_v1_arith, tasks_v1_cond, tasks_v1_list  # noqa: E402

for _mod in (tasks_v1_arith, tasks_v1_cond, tasks_v1_list):
    TASKS.extend(_mod.TASKS)

# ---------------------------------------------------------------------------


def py_signature(header: str) -> str:
    return header.split("\n")[0]


def contracts(header: str) -> list[str]:
    return [l.strip() for l in header.split("\n")[1:] if l.strip()]


def gen_value(spec, rng):
    if spec[0] == "int":
        return rng.randint(spec[1], spec[2])
    _, lo, hi, a, b, s = spec
    xs = [rng.randint(a, b) for _ in range(rng.randint(lo, hi))]
    return sorted(xs) if s else xs


def default_spec(ty):
    if ty == veri.INT:
        return ("int", -20, 20)
    if ty == veri.BOOL:
        return ("bool",)
    return ("list", 0, 8, -20, 20, False)


def run_py(src: str, name: str, args):
    ns: dict = {}
    exec(src, ns)
    return ns[name](*[veri.copyv(a) for a in args])


def build(n_random: int = 8, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    names = set()
    for t in TASKS:
        assert t["name"] not in names, t["name"]
        names.add(t["name"])
        r = veri.analyze(t["veri"])
        assert r["ok"], (t["name"], r["errors"])
        prog = r["program"]
        f = prog.funcs[t["name"]]
        specs = {pn: t["gen"].get(pn) or default_spec(pt) for pn, pt in f.params}
        inputs = [list(e) for e in t["examples"]]
        tries = 0
        while len(inputs) < len(t["examples"]) + n_random and tries < 5000:
            tries += 1
            args = [rng.random() < 0.5 if specs[pn] == ("bool",) else gen_value(specs[pn], rng) for pn, _ in f.params]
            if args in inputs:
                continue
            try:
                veri.call(prog, t["name"], args)
            except veri.VeriError as e:
                if e.kind == "requires_violation":
                    continue
                raise AssertionError((t["name"], args, e.to_dict()))
            inputs.append(args)
        tests = []
        for args in inputs:
            exp_py = run_py(t["py"], t["name"], args)
            exp_veri = veri.call(prog, t["name"], args)  # raises if a contract is false
            assert exp_py == exp_veri and type(exp_py) is type(exp_veri), (t["name"], args, exp_py, exp_veri)
            tests.append({"args": args, "expected": exp_py})
        out.append(dict(name=t["name"], cat=t["cat"], desc=t["desc"], header=t["header"],
                        py_signature=py_signature(t["header"]), contracts=contracts(t["header"]),
                        ref_py=t["py"], ref_veri=t["veri"], n_examples=min(2, len(t["examples"])), tests=tests,
                        spec_intent=t.get("spec"), version="v0" if t.get("spec") is None else "v1"))
    return out


def split(tasks: list[dict], seed: int = 1, test_frac: float = 1 / 3):
    """v0 tasks keep their v0 split (data/split_v0.json), so the released adapters were never trained on a
    test task. New tasks are split stratified by category (seed 1, 1/3 test)."""
    with open("data/split_v0.json") as fh:
        v0 = json.load(fh)
    by = {t["name"]: t for t in tasks}
    train = [by[n] for n in v0["train"]]
    test = [by[n] for n in v0["test"]]
    rest = [t for t in tasks if t["version"] == "v1"]
    assert len(train) + len(test) + len(rest) == len(tasks)
    t2, t3 = split_new(rest, seed, test_frac)
    return train + t2, test + t3


def split_new(tasks: list[dict], seed: int, test_frac: float):
    """Split stratified by category."""
    rng = random.Random(seed)
    train, test = [], []
    for cat in sorted({t["cat"] for t in tasks}):
        group = [t for t in tasks if t["cat"] == cat]
        rng.shuffle(group)
        k = round(len(group) * test_frac)
        test += group[:k]
        train += group[k:]
    return train, test


if __name__ == "__main__":
    import os
    tasks = build()
    train, test = split(tasks)
    os.makedirs("data", exist_ok=True)
    with open("data/tasks.json", "w") as fh:
        json.dump({"train": train, "test": test}, fh, indent=1)
    from collections import Counter
    print(f"{len(tasks)} tasks verified ({Counter(t['cat'] for t in tasks)}), "
          f"{sum(len(t['tests']) for t in tasks)} tests in total")
    print(f"train={len(train)} test={len(test)}")
    print("test:", [t["name"] for t in test])
