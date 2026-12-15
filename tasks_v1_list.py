"""v1 tasks, category 'list'. Same format as tasks.py: T(name, cat, desc, header, py, body, examples, gen, spec)."""
TASKS = []
L = lambda lo=0, hi=8, a=-20, b=20, s=False: ("list", lo, hi, a, b, s)


def T(name, cat, desc, header, py, body, examples, gen=None, spec=None):
    assert spec in ("strong", "weak"), name
    TASKS.append(dict(name=name, cat=cat, desc=desc, header=header.strip("\n"), py=py.strip("\n"),
                      veri=header.strip("\n") + "\n" + body.strip("\n"), examples=examples, gen=gen or {},
                      spec=spec))


# ============================ strong specifications ==========================

T("insert_sorted", "list",
  "xs is sorted in non-decreasing order. Return a new list, sorted in non-decreasing order, that contains the "
  "elements of xs plus one extra copy of v (duplicates are kept).", """
def insert_sorted(xs: list[int], v: int) -> list[int]:
    requires all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    ensures len(result) == len(xs) + 1
    ensures all(result[i] <= result[i + 1] for i in range(len(result) - 1))
    ensures all(len([y for y in result if y == x]) == len([y for y in xs if y == x]) + (1 if x == v else 0) for x in result)
""", """
def insert_sorted(xs: list[int], v: int) -> list[int]:
    pos = next((i for i, x in enumerate(xs) if x > v), len(xs))
    return xs[:pos] + [v] + xs[pos:]
""", """
    let i: int = 0
    while i < len(xs) and xs[i] < v:
        i = i + 1
    return xs[:i] + [v] + xs[i:]
""", [([1, 3, 5], 4), ([2, 2, 6], 2), ([], 7)], {"xs": L(0, 7, 0, 8, True), "v": ("int", 0, 9)}, "strong")

T("argmax_abs", "list",
  "xs is non-empty. Return the index of the element with the largest absolute value. If several elements share "
  "the largest absolute value (e.g. -4 and 4), return the smallest such index.", """
def argmax_abs(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures 0 <= result < len(xs)
    ensures all(abs(x) <= abs(xs[result]) for x in xs)
    ensures all(abs(x) < abs(xs[result]) for x in xs[:result])
""", """
def argmax_abs(xs: list[int]) -> int:
    return max(range(len(xs)), key=lambda i: abs(xs[i]))
""", """
    let best: int = 0
    for i in range(1, len(xs)):
        if abs(xs[i]) > abs(xs[best]):
            best = i
    return best
""", [([3, -7, 5],), ([-4, 2, 4],), ([0],)], {"xs": L(1, 8, -6, 6)}, "strong")

T("remove_first", "list",
  "Return a copy of xs with only the FIRST occurrence of v removed (later occurrences are kept). If v does not "
  "occur in xs, return xs unchanged.", """
def remove_first(xs: list[int], v: int) -> list[int]:
    ensures (v not in xs and result == xs) or any(xs[i] == v and v not in xs[:i] and result == xs[:i] + xs[i + 1:] for i in range(len(xs)))
""", """
def remove_first(xs: list[int], v: int) -> list[int]:
    out = list(xs)
    if v in out:
        out.remove(v)
    return out
""", """
    for i in range(len(xs)):
        if xs[i] == v:
            return xs[:i] + xs[i + 1:]
    return xs
""", [([3, 1, 3, 2], 3), ([1, 2], 5), ([], 0)], {"xs": L(0, 8, 0, 4), "v": ("int", 0, 4)}, "strong")

T("common_prefix_len", "list",
  "Return the length of the longest common prefix of xs and ys: the largest n such that xs[i] == ys[i] for every "
  "i < n. It is 0 if the first elements differ or if one of the lists is empty, and at most the length of the "
  "shorter list.", """
def common_prefix_len(xs: list[int], ys: list[int]) -> int:
    ensures 0 <= result <= min(len(xs), len(ys))
    ensures xs[:result] == ys[:result]
    ensures result == min(len(xs), len(ys)) or xs[result] != ys[result]
""", """
def common_prefix_len(xs: list[int], ys: list[int]) -> int:
    n = 0
    for a, b in zip(xs, ys):
        if a != b:
            break
        n += 1
    return n
""", """
    let n: int = 0
    while n < len(xs) and n < len(ys) and xs[n] == ys[n]:
        n = n + 1
    return n
""", [([1, 2, 3, 4], [1, 2, 5]), ([1, 2], [1, 2, 3]), ([], [4])], {"xs": L(0, 6, 0, 2), "ys": L(0, 6, 0, 2)}, "strong")

T("move_zeros_end", "list",
  "Return a list made of the non-zero elements of xs in their original order, followed by all the zeros of xs "
  "(the result has the same length as xs).", """
def move_zeros_end(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
    ensures [x for x in result if x != 0] == [x for x in xs if x != 0]
    ensures all(result[i] != 0 or all(y == 0 for y in result[i:]) for i in range(len(result)))
""", """
def move_zeros_end(xs: list[int]) -> list[int]:
    nonzero = [x for x in xs if x]
    return nonzero + [0] * (len(xs) - len(nonzero))
""", """
    let out: list[int] = []
    let zeros: int = 0
    for x in xs:
        if x == 0:
            zeros = zeros + 1
        else:
            out.append(x)
    for k in range(zeros):
        out.append(0)
    return out
""", [([0, 3, 0, -1, 2],), ([0, 0],), ([],)], {"xs": L(0, 8, -3, 3)}, "strong")

T("equilibrium_index", "list",
  "Return the smallest index i such that the sum of the elements before position i equals the sum of the elements "
  "after position i (xs[i] itself is on neither side; an empty side sums to 0). Return -1 if there is no such "
  "index, in particular for an empty list.", """
def equilibrium_index(xs: list[int]) -> int:
    ensures -1 <= result < len(xs)
    ensures result == -1 or sum(xs[:result]) == sum(xs[result + 1:])
    ensures all(sum(xs[:i]) != sum(xs[i + 1:]) for i in range(result if result >= 0 else len(xs)))
""", """
def equilibrium_index(xs: list[int]) -> int:
    total, left = sum(xs), 0
    for i, x in enumerate(xs):
        if 2 * left == total - x:
            return i
        left += x
    return -1
""", """
    let total: int = sum(xs)
    let left: int = 0
    for i in range(len(xs)):
        if left == total - left - xs[i]:
            return i
        left = left + xs[i]
    return -1
""", [([1, 7, 3, 6, 5, 6],), ([1, 2, 3],), ([],)], {"xs": L(0, 7, -3, 3)}, "strong")

T("majority_element", "list",
  "xs contains a value that occurs strictly more than len(xs) / 2 times (more than half of the positions). "
  "Return that value.", """
def majority_element(xs: list[int]) -> int:
    requires any(2 * len([y for y in xs if y == x]) > len(xs) for x in xs)
    ensures 2 * len([y for y in xs if y == result]) > len(xs)
""", """
def majority_element(xs: list[int]) -> int:
    return max(set(xs), key=xs.count)
""", """
    let cand: int = xs[0]
    let cnt: int = 0
    for x in xs:
        if cnt == 0:
            cand = x
        if x == cand:
            cnt = cnt + 1
        else:
            cnt = cnt - 1
    return cand
""", [([2, 1, 2, 2, 3],), ([0, 1, 1],), ([5],)], {"xs": L(1, 7, 0, 2)}, "strong")

T("sorted_union", "list",
  "xs and ys are each sorted in strictly increasing order (no value repeats inside a list). Return, in strictly "
  "increasing order, every value that occurs in xs or in ys, each exactly once.", """
def sorted_union(xs: list[int], ys: list[int]) -> list[int]:
    requires all(xs[i] < xs[i + 1] for i in range(len(xs) - 1))
    requires all(ys[i] < ys[i + 1] for i in range(len(ys) - 1))
    ensures all(result[i] < result[i + 1] for i in range(len(result) - 1))
    ensures all(x in result for x in xs) and all(y in result for y in ys)
    ensures all(z in xs or z in ys for z in result)
""", """
def sorted_union(xs: list[int], ys: list[int]) -> list[int]:
    return sorted(set(xs) | set(ys))
""", """
    let i: int = 0
    let j: int = 0
    let out: list[int] = []
    while i < len(xs) and j < len(ys):
        if xs[i] < ys[j]:
            out.append(xs[i])
            i = i + 1
        elif ys[j] < xs[i]:
            out.append(ys[j])
            j = j + 1
        else:
            out.append(xs[i])
            i = i + 1
            j = j + 1
    return out + xs[i:] + ys[j:]
""", [([1, 4, 6], [2, 4, 7]), ([], [3, 5]), ([2], [])],
  {"xs": L(0, 5, 0, 12, True), "ys": L(0, 5, 0, 12, True)}, "strong")

T("lower_bound", "list",
  "xs is sorted in non-decreasing order. Return the first index i such that xs[i] >= v, or len(xs) if every "
  "element is smaller than v (equivalently: the number of elements strictly less than v).", """
def lower_bound(xs: list[int], v: int) -> int:
    requires all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
    ensures 0 <= result <= len(xs)
    ensures all(x < v for x in xs[:result])
    ensures all(x >= v for x in xs[result:])
""", """
def lower_bound(xs: list[int], v: int) -> int:
    return sum(1 for x in xs if x < v)
""", """
    let lo: int = 0
    let hi: int = len(xs)
    while lo < hi:
        let mid: int = (lo + hi) // 2
        if xs[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo
""", [([1, 3, 3, 5], 3), ([1, 2], 9), ([], 4)], {"xs": L(0, 8, 0, 10, True), "v": ("int", 0, 11)}, "strong")

T("positions_of", "list",
  "Return the list of all indexes i, in increasing order, such that xs[i] == v ([] if v does not occur).", """
def positions_of(xs: list[int], v: int) -> list[int]:
    ensures all(result[k] < result[k + 1] for k in range(len(result) - 1))
    ensures all(0 <= i < len(xs) and xs[i] == v for i in result)
    ensures len(result) == len([x for x in xs if x == v])
""", """
def positions_of(xs: list[int], v: int) -> list[int]:
    return [i for i, x in enumerate(xs) if x == v]
""", """
    let out: list[int] = []
    for i in range(len(xs)):
        if xs[i] == v:
            out.append(i)
    return out
""", [([2, 5, 2, 2, 7], 2), ([1, 3], 4), ([], 0)], {"xs": L(0, 8, 0, 3), "v": ("int", 0, 3)}, "strong")

T("median_odd", "list",
  "xs has an odd number of elements. Return its median: the element in the middle position once xs is sorted "
  "(duplicates count, e.g. the median of [3, 1, 3] is 3).", """
def median_odd(xs: list[int]) -> int:
    requires len(xs) % 2 == 1
    ensures result in xs
    ensures 2 * len([x for x in xs if x < result]) < len(xs)
    ensures 2 * len([x for x in xs if x > result]) < len(xs)
""", """
def median_odd(xs: list[int]) -> int:
    return sorted(xs)[len(xs) // 2]
""", """
    let s: list[int] = sorted(xs)
    return s[len(s) // 2]
""", [([7, 1, 4],), ([3, 1, 3],), ([-2],)], {"xs": L(1, 7, -5, 5)}, "strong")

T("missing_number", "list",
  "xs contains n distinct values, all taken from 0, 1, ..., n, so exactly one value of that range is absent "
  "(xs may be in any order; for n = 0, xs is empty and the answer is 0). Return the absent value.", """
def missing_number(xs: list[int], n: int) -> int:
    requires len(xs) == n
    requires all(0 <= x <= n for x in xs)
    requires all(xs[i] not in xs[:i] for i in range(len(xs)))
    ensures 0 <= result <= n
    ensures result not in xs
""", """
def missing_number(xs: list[int], n: int) -> int:
    return next(k for k in range(n + 1) if k not in xs)
""", """
    return n * (n + 1) // 2 - sum(xs)
""", [([3, 0, 1], 3), ([1, 2], 2), ([], 0)], {"xs": L(0, 5, 0, 5), "n": ("int", 0, 5)}, "strong")


# ============================ weak specifications ============================

T("count_distinct", "list", "Return the number of distinct values in xs (0 for an empty list).", """
def count_distinct(xs: list[int]) -> int:
    ensures 0 <= result <= len(xs)
    ensures len(xs) == 0 or result >= 1
""", """
def count_distinct(xs: list[int]) -> int:
    return len(set(xs))
""", """
    let seen: list[int] = []
    for x in xs:
        if x not in seen:
            seen.append(x)
    return len(seen)
""", [([3, 1, 3, 2, 1],), ([4, 4],), ([],)], {"xs": L(0, 8, 0, 4)}, "weak")

T("is_subsequence", "list",
  "Return True if xs is a subsequence of ys, i.e. xs can be obtained from ys by deleting zero or more elements "
  "without changing the order of the remaining ones. The empty list is a subsequence of every list.", """
def is_subsequence(xs: list[int], ys: list[int]) -> bool:
    ensures not result or len(xs) <= len(ys)
    ensures not result or all(x in ys for x in xs)
""", """
def is_subsequence(xs: list[int], ys: list[int]) -> bool:
    it = iter(ys)
    return all(x in it for x in xs)
""", """
    let j: int = 0
    for x in xs:
        while j < len(ys) and ys[j] != x:
            j = j + 1
        if j == len(ys):
            return False
        j = j + 1
    return True
""", [([1, 3], [1, 2, 3]), ([3, 1], [1, 2, 3]), ([], [5])], {"xs": L(0, 3, 0, 2), "ys": L(0, 6, 0, 2)}, "weak")

T("evens_first", "list",
  "Return a list containing the even elements of xs (x % 2 == 0) in their original order, followed by the odd "
  "elements of xs in their original order.", """
def evens_first(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
    ensures all(x in xs for x in result)
""", """
def evens_first(xs: list[int]) -> list[int]:
    return [x for x in xs if x % 2 == 0] + [x for x in xs if x % 2 == 1]
""", """
    let evens: list[int] = []
    let odds: list[int] = []
    for x in xs:
        if x % 2 == 0:
            evens.append(x)
        else:
            odds.append(x)
    return evens + odds
""", [([3, 2, 5, 8, 4],), ([1, 3],), ([],)], {"xs": L(0, 8, -9, 9)}, "weak")

T("chunk_sums", "list",
  "Split xs into consecutive blocks of k elements (the last block may be shorter) and return the list of the "
  "block sums, in order. For example chunk_sums([1, 2, 3, 4, 5], 2) == [3, 7, 5]. k is at least 1.", """
def chunk_sums(xs: list[int], k: int) -> list[int]:
    requires k >= 1
    ensures len(result) == (len(xs) + k - 1) // k
    ensures sum(result) == sum(xs)
""", """
def chunk_sums(xs: list[int], k: int) -> list[int]:
    return [sum(xs[i:i + k]) for i in range(0, len(xs), k)]
""", """
    let out: list[int] = []
    let i: int = 0
    while i < len(xs):
        out.append(sum(xs[i:min(i + k, len(xs))]))
        i = i + k
    return out
""", [([1, 2, 3, 4, 5], 2), ([4, -1, 6], 3), ([], 2)], {"k": ("int", 1, 4)}, "weak")

T("replace_value", "list",
  "Return a copy of xs in which every element equal to old is replaced by new; the other elements stay "
  "unchanged and in place.", """
def replace_value(xs: list[int], old: int, new: int) -> list[int]:
    ensures len(result) == len(xs)
    ensures old == new or old not in result
""", """
def replace_value(xs: list[int], old: int, new: int) -> list[int]:
    return [new if x == old else x for x in xs]
""", """
    let out: list[int] = []
    for x in xs:
        if x == old:
            out.append(new)
        else:
            out.append(x)
    return out
""", [([1, 2, 1, 3], 1, 9), ([4, 5], 7, 0), ([], 1, 2)],
  {"xs": L(0, 8, 0, 4), "old": ("int", 0, 4), "new": ("int", 0, 4)}, "weak")

T("longest_window_at_most", "list",
  "All elements of xs are non-negative and k >= 0. Return the length of the longest contiguous sublist "
  "xs[i:j] whose sum is at most k (0 if no element is at most k, in particular for an empty list).", """
def longest_window_at_most(xs: list[int], k: int) -> int:
    requires k >= 0
    requires all(x >= 0 for x in xs)
    ensures 0 <= result <= len(xs)
    ensures result >= 1 or all(x > k for x in xs)
""", """
def longest_window_at_most(xs: list[int], k: int) -> int:
    n = len(xs)
    return max((j - i for i in range(n) for j in range(i, n + 1) if sum(xs[i:j]) <= k), default=0)
""", """
    let best: int = 0
    let lo: int = 0
    let s: int = 0
    for hi in range(len(xs)):
        s = s + xs[hi]
        while s > k:
            s = s - xs[lo]
            lo = lo + 1
        best = max(best, hi - lo + 1)
    return best
""", [([2, 1, 3, 1, 1], 4), ([5, 6], 3), ([], 0)], {"xs": L(0, 8, 0, 6), "k": ("int", 0, 12)}, "weak")

T("leaders", "list",
  "Return, in their original order, the elements of xs that are strictly greater than every element to their "
  "right. The last element is always included when xs is non-empty; [] for an empty list.", """
def leaders(xs: list[int]) -> list[int]:
    ensures len(result) <= len(xs)
    ensures all(x in xs for x in result)
    ensures len(xs) == 0 or (len(result) > 0 and result[len(result) - 1] == xs[len(xs) - 1])
""", """
def leaders(xs: list[int]) -> list[int]:
    out = []
    for x in reversed(xs):
        if not out or x > out[-1]:
            out.append(x)
    return out[::-1]
""", """
    let out: list[int] = []
    let i: int = len(xs) - 1
    while i >= 0:
        if len(out) == 0 or xs[i] > out[0]:
            out = [xs[i]] + out
        i = i - 1
    return out
""", [([16, 17, 4, 3, 5, 2],), ([3, 3, 1],), ([],)], {"xs": L(0, 8, 0, 6)}, "weak")

T("sign_changes", "list",
  "Return the number of indexes i such that xs[i] and xs[i + 1] have opposite signs (one strictly positive and "
  "the other strictly negative). A zero never takes part in a sign change.", """
def sign_changes(xs: list[int]) -> int:
    ensures result >= 0
    ensures result <= max(len(xs) - 1, 0)
""", """
def sign_changes(xs: list[int]) -> int:
    return sum(1 for a, b in zip(xs, xs[1:]) if a * b < 0)
""", """
    let c: int = 0
    for i in range(len(xs) - 1):
        if (xs[i] > 0 and xs[i + 1] < 0) or (xs[i] < 0 and xs[i + 1] > 0):
            c = c + 1
    return c
""", [([1, -2, 0, -3, 4],), ([2, 5],), ([],)], {"xs": L(0, 8, -3, 3)}, "weak")

T("drop_while_less", "list",
  "Remove the longest prefix of xs whose elements are all strictly less than t, and return the rest of xs "
  "unchanged (possibly [], possibly all of xs).", """
def drop_while_less(xs: list[int], t: int) -> list[int]:
    ensures len(result) <= len(xs)
    ensures len(result) == 0 or result[0] >= t
""", """
def drop_while_less(xs: list[int], t: int) -> list[int]:
    i = 0
    while i < len(xs) and xs[i] < t:
        i += 1
    return xs[i:]
""", """
    for i in range(len(xs)):
        if xs[i] >= t:
            return xs[i:]
    return []
""", [([1, 2, 5, 0, 7], 3), ([4, 1], 2), ([], 1)], {"xs": L(0, 8, 0, 6), "t": ("int", 0, 6)}, "weak")

T("max_pair_sum", "list",
  "xs has at least two elements. Return the largest value of xs[i] + xs[j] over two different positions i != j "
  "(equal values at different positions may be used, e.g. 10 for [5, 1, 5]).", """
def max_pair_sum(xs: list[int]) -> int:
    requires len(xs) >= 2
    ensures result <= 2 * max(xs)
    ensures result >= xs[0] + xs[1]
""", """
def max_pair_sum(xs: list[int]) -> int:
    return sum(sorted(xs)[-2:])
""", """
    let a: int = max(xs[0], xs[1])
    let b: int = min(xs[0], xs[1])
    for x in xs[2:]:
        if x > a:
            b = a
            a = x
        elif x > b:
            b = x
    return a + b
""", [([3, 9, 1, 7],), ([5, 1, 5],), ([-4, -2],)], {"xs": L(2, 8, -10, 10)}, "weak")

T("run_lengths", "list",
  "Split xs into maximal runs of equal consecutive elements and return the list of the run lengths, in order. "
  "For example run_lengths([4, 4, 1, 4, 4, 4]) == [2, 1, 3]; [] for an empty list.", """
def run_lengths(xs: list[int]) -> list[int]:
    ensures sum(result) == len(xs)
    ensures all(r >= 1 for r in result)
""", """
def run_lengths(xs: list[int]) -> list[int]:
    from itertools import groupby
    return [len(list(g)) for _, g in groupby(xs)]
""", """
    let out: list[int] = []
    let i: int = 0
    while i < len(xs):
        let j: int = i
        while j < len(xs) and xs[j] == xs[i]:
            j = j + 1
        out.append(j - i)
        i = j
    return out
""", [([4, 4, 1, 4, 4, 4],), ([7],), ([],)], {"xs": L(0, 8, 0, 2)}, "weak")

T("has_duplicate", "list", "Return True if some value occurs at least twice in xs, False otherwise.", """
def has_duplicate(xs: list[int]) -> bool:
""", """
def has_duplicate(xs: list[int]) -> bool:
    return len(set(xs)) < len(xs)
""", """
    for i in range(len(xs)):
        if xs[i] in xs[i + 1:]:
            return True
    return False
""", [([3, 1, 4, 1],), ([1, 2, 3],), ([],)], {"xs": L(0, 6, 0, 9)}, "weak")

T("suffix_sums", "list",
  "Return the list of suffix sums: result[i] = xs[i] + xs[i + 1] + ... + xs[len(xs) - 1] ([] for an empty list).", """
def suffix_sums(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
    ensures len(xs) == 0 or result[0] == sum(xs)
""", """
def suffix_sums(xs: list[int]) -> list[int]:
    return [sum(xs[i:]) for i in range(len(xs))]
""", """
    let out: list[int] = []
    let s: int = 0
    let i: int = len(xs) - 1
    while i >= 0:
        s = s + xs[i]
        out = [s] + out
        i = i - 1
    return out
""", [([1, 2, 3],), ([5, -5, 2],), ([],)], {}, "weak")

T("count_records", "list",
  "Return how many elements of xs are strictly greater than every element before them. The first element always "
  "counts when xs is non-empty; 0 for an empty list.", """
def count_records(xs: list[int]) -> int:
    ensures 0 <= result <= len(xs)
    ensures len(xs) == 0 or result >= 1
""", """
def count_records(xs: list[int]) -> int:
    return sum(1 for i, x in enumerate(xs) if all(y < x for y in xs[:i]))
""", """
    if len(xs) == 0:
        return 0
    let c: int = 1
    let best: int = xs[0]
    for x in xs[1:]:
        if x > best:
            c = c + 1
            best = x
    return c
""", [([3, 1, 4, 4, 5],), ([5, 2],), ([],)], {"xs": L(0, 8, 0, 6)}, "weak")
