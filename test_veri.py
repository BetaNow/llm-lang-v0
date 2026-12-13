"""Tests unitaires du langage Veri (pytest)."""
import pytest

from veri import VeriError, analyze, call


def ok(src):
    r = analyze(src)
    assert r["ok"], r["errors"]
    return r["program"]


def errkinds(src):
    r = analyze(src)
    assert not r["ok"]
    return [e["kind"] for e in r["errors"]]


def run_err(src, fn, *args):
    with pytest.raises(VeriError) as ei:
        call(ok(src), fn, list(args))
    return ei.value.to_dict()


# --- execution correcte -----------------------------------------------------

def test_loop_and_contracts():
    p = ok("""
def sum_pos(xs: list[int]) -> int:
    ensures result >= 0
    let s: int = 0
    for x in xs:
        if x > 0:
            s += x
    return s
""")
    assert call(p, "sum_pos", [[1, -2, 3]]) == 4


def test_while_recursion_helpers():
    p = ok("""
def gcd(a: int, b: int) -> int:
    requires a >= 0 and b >= 0
    if b == 0:
        return a
    return gcd(b, a % b)

def lcm(a: int, b: int) -> int:
    requires a > 0 and b > 0
    ensures result % a == 0 and result % b == 0
    return a * b // gcd(a, b)

def count_down(n: int) -> int:
    let c: int = 0
    while n > 0:
        n -= 1
        c += 1
    return c
""")
    assert call(p, "gcd", [12, 18]) == 6
    assert call(p, "lcm", [4, 6]) == 12
    assert call(p, "count_down", [5]) == 5


def test_lists_comprehension_slice_ternary():
    p = ok("""
def f(xs: list[int]) -> list[int]:
    let ys: list[int] = [x * 2 for x in xs if x % 2 == 0]
    ys.append(len(xs[1:]))
    let z: int = 1 if 0 < len(xs) <= 3 else 0
    ys[0] = ys[0] + z
    return ys + sorted([3, 1]) + reversed([5, 6])
""")
    assert call(p, "f", [[2, 3, 4]]) == [5, 8, 2, 1, 3, 6, 5]


def test_value_semantics_no_aliasing():
    p = ok("""
def g(xs: list[int]) -> list[int]:
    let ys: list[int] = xs
    ys.append(1)
    return xs
""")
    assert call(p, "g", [[0]]) == [0]


def test_ensures_sees_entry_values_of_params():
    p = ok("""
def h(n: int) -> int:
    ensures result == n * 2
    let r: int = n * 2
    n = 0
    return r
""")
    assert call(p, "h", [4]) == 8


def test_result_can_be_a_local_variable():
    p = ok("""
def f(n: int) -> int:
    ensures result == n + 1
    let result: int = n + 1
    return result
""")
    assert call(p, "f", [1]) == 2


# --- erreurs de parse -------------------------------------------------------

@pytest.mark.parametrize("src,needle", [
    ("def f(x: int) -> int:\n    return x / 2\n", "'//'"),
    ("def f(x) -> int:\n    return x\n", "type annotation"),
    ("def f(x: int):\n    return x\n", "return type"),
    ("def f(x: int) -> int:\n    y = 1\n    return x\n", None),  # passe le parse, echoue au check
    ("def f(x: int) -> int:\n    y: int = 1\n    return x\n", "let"),
    ("def f(x: int) -> int:\n    return x\n    requires x > 0\n", "start of the function"),
    ("def f(x: str) -> int:\n    return 1\n", "unknown type"),
    ("x = 1\n", "top level"),
])
def test_parse_errors(src, needle):
    r = analyze(src)
    if needle is None:
        assert r["stage"] == "check"
        return
    assert r["stage"] == "parse"
    e = r["errors"][0]
    assert e["kind"] == "parse_error" and needle in e["message"] and isinstance(e["line"], int)


# --- erreurs statiques ------------------------------------------------------

@pytest.mark.parametrize("body,kind", [
    ("    return True\n", "type_error"),                         # mauvais type de retour
    ("    if x:\n        return 1\n    return 0\n", "type_error"),  # pas de truthiness
    ("    return x + True\n", "type_error"),
    ("    return y\n", "name_error"),
    ("    y = 3\n    return x\n", "name_error"),               # pas declaree
    ("    let x: int = 1\n    return x\n", "name_error"),       # redeclaration
    ("    if x > 0:\n        return 1\n", "missing_return"),
    ("    if x > 0:\n        let y: int = 1\n    return y\n", "name_error"),  # portee de bloc
    ("    return foo(x)\n", "name_error"),
    ("    return len(x)\n", "type_error"),
    ("    let xs: list[int] = [1, True]\n    return 0\n", "type_error"),
])
def test_static_errors(body, kind):
    src = "def f(x: int) -> int:\n" + body
    assert kind in errkinds(src)


def test_error_line_numbers():
    r = analyze("def f(x: int) -> int:\n    let y: int = 0\n    return y + True\n")
    assert r["errors"][0]["line"] == 3


# --- erreurs a l'execution --------------------------------------------------

def test_requires_and_ensures_violations():
    src = """
def f(x: int) -> int:
    requires x >= 0
    ensures result > x
    return x
"""
    e = run_err(src, "f", -1)
    assert e["kind"] == "requires_violation" and e["line"] == 3
    e = run_err(src, "f", 2)
    assert e["kind"] == "ensures_violation" and e["line"] == 4 and "result=2" in e["message"]


def test_negative_index_is_an_error():
    e = run_err("def last(xs: list[int]) -> int:\n    return xs[len(xs) - 1]\n", "last", [])
    assert e["kind"] == "index_error" and "negative" in e["message"]


def test_zero_division_timeout_recursion_assert():
    assert run_err("def f(x: int) -> int:\n    return 1 // x\n", "f", 0)["kind"] == "zero_division"
    assert run_err("def f(x: int) -> int:\n    while True:\n        x += 1\n", "f", 0)["kind"] == "timeout"
    assert run_err("def f(x: int) -> int:\n    return f(x + 1)\n", "f", 0)["kind"] == "recursion_limit"
    assert run_err("def f(x: int) -> int:\n    assert x > 0\n    return x\n", "f", 0)["kind"] == "assert_violation"


def test_errors_are_json_serialisable():
    import json
    r = analyze("def f(x: int) -> int:\n    return y\n")
    json.dumps(r["errors"])


def test_break_continue():
    p = ok("""
def f(xs: list[int]) -> int:
    let s: int = 0
    for x in xs:
        if x < 0:
            continue
        if x > 100:
            break
        s += x
    let i: int = 0
    while True:
        i += 1
        if i >= 3:
            break
    return s + i
""")
    assert call(p, "f", [[1, -5, 2, 200, 7]]) == 6
    assert analyze("def f(x: int) -> int:\n    break\n")["errors"][0]["kind"] == "parse_error"
