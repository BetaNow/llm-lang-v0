"""Hand-written postconditions for the 48 TRAINING tasks, used only for the supervised warm-up (sft_warmup.py).

Every clause mentions `result` and is checked by `python sft_contracts.py`:
  * it passes the Veri checker inside the reference solution;
  * the reference solution still passes every test with it (sound);
  * its share of rejected silent wrong outputs (harness.grade_contracts score_v3) is printed per task.
Test tasks get NO hand-written contracts: the test set stays untouched.
"""
from __future__ import annotations

import harness

POW10 = "[1000000000, 100000000, 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1]"
POW2 = "[2, 4, 8, 16, 32, 64, 128, 256, 512]"

CONTRACTS = {
    "max3": ["ensures result == max(a, b, c)"],
    "sign": ["ensures (result == -1) == (x < 0)", "ensures (result == 0) == (x == 0)"],
    "power": ["ensures exp != 0 or result == 1",
              "ensures exp != 1 or result == base",
              "ensures exp < 2 or result == base * base * (result // (base * base) if base != 0 else 0)",
              "ensures base != 1 or result == 1",
              "ensures exp % 2 == 1 or result >= 0"],
    "reverse_number": ["ensures (result == 0) == (n == 0)",
                       f"ensures n == 0 or result % 10 == [n // d for d in {POW10} if n // d > 0][0] % 10"],
    "int_sqrt": ["ensures result <= n"],
    "lcm": ["ensures result <= a * b",
            "ensures result == a * b // max([d for d in range(1, min(a, b) + 1) if a % d == 0 and b % d == 0])"],
    "collatz_steps": ["ensures (result == 0) == (n == 1)",
                      f"ensures result >= len([p for p in {POW2} if p <= n])"],
    "digit_sum": ["ensures result % 9 == n % 9", "ensures result <= n", "ensures (result == 0) == (n == 0)"],
    "factorial": ["ensures result == [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600][n]"],
    "count_digits": [f"ensures result == 1 + len([d for d in {POW10} if d > 1 and n >= d])"],
    "clamp": ["ensures result == (lo if x < lo else (hi if x > hi else x))"],
    "binary_ones": ["ensures (result == 0) == (n == 0)",
                    "ensures n % 2 == 0 or result >= 1",
                    f"ensures result <= 1 + len([p for p in {POW2} if p <= n])"],
    "fib": ["ensures n > 1 or result == n",
            "ensures result == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, "
            "6765, 10946, 17711, 28657, 46368, 75025, 121393, 196418, 317811, 514229, 832040][n]"],
    "grade": ["ensures result == (4 if score >= 90 else (3 if score >= 80 else (2 if score >= 70 else "
              "(1 if score >= 60 else 0))))"],
    "days_in_month": ["ensures m != 2 or result == (29 if leap else 28)",
                      "ensures m == 2 or result == (30 if m in [4, 6, 9, 11] else 31)"],
    "is_leap": ["ensures result == ((year % 4 == 0 and year % 100 != 0) or year % 400 == 0)"],
    "same_sign": ["ensures result == ((a > 0 and b > 0) or (a < 0 and b < 0))"],
    "median3": ["ensures result == a + b + c - max(a, b, c) - min(a, b, c)"],
    "quadrant": ["ensures result == (1 if x > 0 and y > 0 else (2 if x < 0 and y > 0 else (3 if x < 0 else 4)))"],
    "tax": ["ensures income > 10000 or result == 0",
            "ensures income <= 10000 or income > 40000 or result == (income - 10000) * 20 // 100",
            "ensures income <= 40000 or result == 6000 + (income - 40000) * 40 // 100"],
    "two_sum_exists": ["ensures result == any(any(xs[i] + xs[j] == t for j in range(i + 1, len(xs))) "
                       "for i in range(len(xs)))"],
    "elementwise_max": ["ensures all(result[i] == max(xs[i], ys[i]) for i in range(len(xs)))"],
    "sum_even_positions": ["ensures result == sum([xs[i] for i in range(0, len(xs), 2)])"],
    "is_sorted": ["ensures result == all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))"],
    "count_occ": ["ensures result == len([x for x in xs if x == v])"],
    "is_palindrome_list": ["ensures result == (xs == reversed(xs))"],
    "digits_of": [f"ensures len(result) == 1 + len([d for d in {POW10} if d > 1 and n >= d])",
                  "ensures result[len(result) - 1] == n % 10",
                  "ensures len(result) == 1 or result[0] != 0",
                  "ensures sum(result) % 9 == n % 9"],
    "clamp_all": ["ensures all(result[i] == min(max(xs[i], lo), hi) for i in range(len(xs)))"],
    "pairwise_diff": ["ensures all(result[i] == xs[i + 1] - xs[i] for i in range(len(result)))"],
    "max_profit": ["ensures all(all(result >= prices[j] - prices[i] for j in range(i + 1, len(prices))) "
                   "for i in range(len(prices)))",
                   "ensures result == 0 or any(any(prices[j] - prices[i] == result for j in range(i + 1, len(prices))) "
                   "for i in range(len(prices)))"],
    "is_permutation": ["ensures result == (sorted(xs) == sorted(ys))"],
    "gcd_list": ["ensures all(any(x % d != 0 for x in xs) for d in range(result + 1, min(xs) + 1))"],
    "count_evens": ["ensures result == len([x for x in xs if x % 2 == 0])"],
    "max_subarray_sum": ["ensures any(any(sum(xs[i:j]) == result for j in range(i + 1, len(xs) + 1)) "
                         "for i in range(len(xs)))",
                         "ensures all(all(sum(xs[i:j]) <= result for j in range(i + 1, len(xs) + 1)) "
                         "for i in range(len(xs)))"],
    "dedupe": ["ensures result == [xs[i] for i in range(len(xs)) if xs[i] not in xs[0:i]]"],
    "remove_value": ["ensures result == [x for x in xs if x != v]"],
    "dot_product": ["ensures result == sum([xs[i] * ys[i] for i in range(len(xs))])"],
    "max_frequency": ["ensures result == max([len([y for y in xs if y == x]) for x in xs])"],
    "count_inversions": ["ensures result == sum([len([j for j in range(i + 1, len(xs)) if xs[i] > xs[j]]) "
                         "for i in range(len(xs))])"],
    "index_of": ["ensures result != -1 or v not in xs", "ensures result == -1 or v not in xs[0:result]"],
    "window_sums": ["ensures all(result[i] == sum(xs[i:i + k]) for i in range(len(result)))"],
    "max_of": ["ensures result == max(xs)"],
    "squares": ["ensures all(result[i] == i * i for i in range(n))"],
    "count_greater": ["ensures result == len([x for x in xs if x > t])"],
    "take_while_positive": ["ensures result == xs[0:len(result)]",
                            "ensures len(result) == len(xs) or xs[len(result)] <= 0"],
    "sum_list": ["ensures result == sum(xs)"],
    "count_peaks": ["ensures result == len([i for i in range(1, len(xs) - 1) if xs[i] > xs[i - 1] and xs[i] > xs[i + 1]])"],
    "last_index_of": ["ensures result != -1 or v not in xs",
                      "ensures result == -1 or v not in xs[result + 1:len(xs)]"],
}


def with_contracts(task, lines=None) -> str:
    """The Veri reference solution with the hand-written postconditions inserted after the specification's."""
    lines = CONTRACTS[task["name"]] if lines is None else lines
    src = task["ref_veri"].split("\n")
    last = max(i for i, l in enumerate(src) if i == 0 or l.strip().startswith(("requires", "ensures")))
    return "\n".join(src[:last + 1] + ["    " + c for c in lines] + src[last + 1:])


if __name__ == "__main__":
    d = harness.load_tasks()
    assert set(CONTRACTS) == {t["name"] for t in d["train"]}, set(CONTRACTS) ^ {t["name"] for t in d["train"]}
    bad, scores = [], []
    for t in d["train"]:
        text = "```veri\n" + with_contracts(t) + "\n```"
        g = harness.grade_veri(text, t)
        c = harness.grade_contracts(text, t)
        ok = g["passed"] and c["sound"] and c["n_result"] == len(CONTRACTS[t["name"]])
        if not ok:
            bad.append(t["name"])
        if c["n_pairs"]:
            scores.append(c["score_v3"])
        print(f"{t['name']:22s} passed={g['passed']!s:5} sound={c['sound']!s:5} result_clauses={c['n_result']} "
              f"rejected={c['rejected']}/{c['n_pairs']} kills={c['kills']}/{c['n_mutants']}"
              + ("" if g["passed"] else f"  ERR {g['errors'][:1]}"))
    print(f"\n{len(d['train']) - len(bad)}/{len(d['train'])} tasks OK; mean score_v3 over tasks with pairs: "
          f"{sum(scores) / max(1, len(scores)):.3f}; problems: {bad}")
