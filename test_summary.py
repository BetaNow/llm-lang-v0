"""Tests of the static analyser (veri_summary.py).

Regression cases (each one a bug or a property found during v2), plus a property test on a slice of the
reference solutions: every test run of the body must lie inside its summary. The full property test over all
164 references and all saved generations is `python static_eval.py --refs --tags ...` (see REPORT_V2.md).

    python -m pytest -q test_summary.py
"""
import harness
import veri
import veri_summary as vs
from static_eval import analyse


def summary(src, name):
    prog = veri.parse(src)
    assert not veri.check(prog)
    sm = vs.Summary(vs.body_only(prog, name), name)
    assert sm.status == "ok", sm.reason
    return sm, sm.to_dict()


def test_abs_diff_is_non_negative():
    _, d = summary("def abs_diff(a: int, b: int) -> int:\n    if a > b:\n        return a - b\n    return b - a\n",
                   "abs_diff")
    assert d["result"]["range"] == [0, None]
    assert d["errors"] == []


def test_reverse_summary_is_only_the_length():
    src = ("def reverse_list(xs: list[int]) -> list[int]:\n    let out: list[int] = []\n"
           "    let i: int = len(xs) - 1\n    while i >= 0:\n        out.append(xs[i])\n        i = i - 1\n"
           "    return out\n")
    _, d = summary(src, "reverse_list")
    assert "len(result) == len(xs)" in d["relations"]
    assert d["errors"] == []  # the loop invariant 0 <= i < len(xs) is found


def test_division_by_zero_is_reported_with_a_witness():
    _, d = summary("def avg(xs: list[int]) -> int:\n    return sum(xs) // len(xs)\n", "avg")
    (e,) = d["errors"]
    assert e["kind"] == "zero_division" and e["example"] == {"xs": []} and e["confirmed"]


def test_counter_bounded_by_length():
    src = ("def count_evens(xs: list[int]) -> int:\n    let c: int = 0\n    for x in xs:\n"
           "        if x % 2 == 0:\n            c += 1\n    return c\n")
    _, d = summary(src, "count_evens")
    assert d["result"]["range"] == [0, None] and "result <= len(xs)" in d["relations"]


def test_max3_proved_and_wrong_max_refuted():
    src = ("def max3(a: int, b: int, c: int) -> int:\n"
           "    ensures result >= a and result >= b and result >= c\n"
           "    ensures result == a or result == b or result == c\n"
           "    let m: int = a\n    if b > m:\n        m = b\n    if c > m:\n        m = c\n    return m\n")
    prog = veri.parse(src)
    sm = vs.Summary(vs.body_only(prog, "max3"), "max3")
    ens = [c for c in prog.funcs["max3"].contracts if c.kind == "ensures"]
    assert sm.check_ensures(ens, run_prog=prog)["verdict"] == "PROVED"
    bad = src.replace("    if c > m:\n        m = c\n", "")
    prog = veri.parse(bad)
    sm = vs.Summary(vs.body_only(prog, "max3"), "max3")
    r = sm.check_ensures(ens, run_prog=prog)
    assert r["verdict"] == "REFUTED" and r["counterexample"]["outcome"]["kind"] == "ensures_violation"


def test_path_specific_interval_is_not_global():
    """Regression: an element interval computed on one branch must not constrain the other branches."""
    t = next(t for s in ("train", "test") for t in harness.load_tasks()[s] if t["name"] == "next_day")
    prog = veri.parse(t["ref_veri"])
    sm = vs.Summary(vs.body_only(prog, "next_day"), "next_day")
    assert sm.admits([31, 12, False], result=[1, 1]) is True


def test_errors_inside_recursive_calls_are_possible():
    """Regression: a recursive call is not analysed, so every error it can raise must be reported."""
    src = ("def ways(n: int) -> int:\n    requires 0 <= n <= 200\n    if n == 0:\n        return 1\n"
           "    if n < 1:\n        return 0\n    return ways(n - 1) + ways(n - 2) + ways(n - 5)\n")
    prog = veri.parse(src)
    sm = vs.Summary(vs.body_only(prog, "ways"), "ways")
    assert sm.admits([5], error=("requires_violation", 2)) is True


def test_reference_solutions_are_inside_their_summaries():
    tasks = [t for s in ("train", "test") for t in harness.load_tasks()[s]][::8]
    for t in tasks:
        rec = analyse(("ref", "```veri\n" + t["ref_veri"] + "\n```", t))
        assert rec["status"] == "ok", (t["name"], rec.get("reason"))
        assert rec["soundness"]["violations"] == [], (t["name"], rec["soundness"]["violations"][:2])
        assert rec["spec"]["verdict"] != "REFUTED", t["name"]
