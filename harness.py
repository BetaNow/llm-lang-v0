"""Prompts (Veri and Python), code extraction, grading and reward.

Used by evaluate.py (pass@1 measurement) and train_grpo.py (GRPO reward)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import veri

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

VERI_SPEC = """\
Veri is a small statically typed language with Python-like syntax, designed so that code can be checked automatically.

Rules:
- Types: int, bool, list[int]. Every parameter and the return value must be annotated: def f(xs: list[int], k: int) -> bool:
- Contracts come first in the body: `requires <bool expr>` (precondition) and `ensures <bool expr>` (postcondition; `result` is the returned value). They are checked at run time.
- Variables MUST be declared with a type before use: `let total: int = 0`. Reassign with `total = total + x`, `total += x`, `xs[i] = v`. Scope is the block: a variable declared inside an if/loop does not exist after it. Re-declaring a name that is already visible is an error. Parameters can be reassigned.
- Statements: let, assignment, if/elif/else, while, for x in <list>, break, continue, return, assert, pass, xs.append(v).
- Expressions: + - * // % (no `/`), == != < <= > >= (chains like 0 <= i < n are allowed), and or not, x in xs, x not in xs, a if c else b, xs[i], xs[a:b], list literals [1, 2], comprehensions [f(x) for x in xs if c], list concatenation xs + ys.
- Conditions must be bool: write `if len(xs) > 0:` not `if xs:`. int and bool never mix.
- Negative indexes are forbidden: use xs[len(xs) - 1], not xs[-1]. Slices need non-negative bounds, no step.
- Builtins (the only functions besides your own): len, abs, min, max (two or more ints, or one list), sum, sorted, reversed (returns a list), range(n) / range(a, b) / range(a, b, step) (returns a list[int]), all(...), any(...).
- Not available: strings, tuples, tuple assignment (a, b = b, a), dicts, sets, None, enumerate, zip, lambda, classes, imports, methods other than append, nested functions. Helper functions may be defined at top level.
- Lists are values: assigning or passing a list copies it.

Example:
```veri
def count_negatives(xs: list[int]) -> int:
    ensures 0 <= result <= len(xs)
    let c: int = 0
    for x in xs:
        if x < 0:
            c += 1
    return c

def last_even_index(xs: list[int]) -> int:
    ensures -1 <= result < len(xs)
    ensures result == -1 or xs[result] % 2 == 0
    let i: int = len(xs) - 1
    while i >= 0:
        if xs[i] % 2 == 0:
            return i
        i = i - 1
    return -1
```"""

SYSTEM_VERI = "You are an expert programmer. You write correct code in the Veri language.\n\n" + VERI_SPEC
SYSTEM_PY = "You are an expert programmer. You write correct, self-contained Python 3 code."


def fmt_val(v) -> str:
    return veri.show(v)


def examples_text(task) -> str:
    lines = []
    for t in task["tests"][: task["n_examples"]]:
        args = ", ".join(fmt_val(a) for a in t["args"])
        lines.append(f"{task['name']}({args}) == {fmt_val(t['expected'])}")
    return "\n".join(lines)


CONTRACT_ASK = ("Also add your own `ensures` clauses, right after the given contracts, that state as precisely as "
                "possible what the result must be. They are checked at run time: a precise contract catches bugs, "
                "but a contract that is false for a correct answer is itself a bug.\n\n")


# Prompt v3: the same request, plus examples of postconditions that pin the result down (bodies omitted;
# none of these functions is in the task bank) and a warning against clauses that only restate the inputs.
CONTRACT_EXAMPLES = (
    "Examples of precise postconditions (function bodies omitted):\n"
    "```veri\n"
    "def count_zeros(xs: list[int]) -> int:\n"
    "    ensures result == len([x for x in xs if x == 0])\n"
    "\n"
    "def doubled(xs: list[int]) -> list[int]:\n"
    "    ensures len(result) == len(xs)\n"
    "    ensures all(result[i] == 2 * xs[i] for i in range(len(xs)))\n"
    "\n"
    "def first_negative_index(xs: list[int]) -> int:\n"
    "    ensures -1 <= result < len(xs)\n"
    "    ensures result == -1 or xs[result] < 0\n"
    "    ensures all(xs[j] >= 0 for j in range(result if result >= 0 else len(xs)))\n"
    "```\n"
    "Each of your `ensures` clauses must mention `result`. A clause about the inputs only "
    "(like `ensures n >= 0`) checks nothing.\n\n")


def contract_prompt_text(ask_contracts) -> str:
    """ask_contracts: False/None (prompt v1), True or "v2" (prompt v2), "v3" (prompt v3)."""
    if not ask_contracts:
        return ""
    return CONTRACT_ASK + (CONTRACT_EXAMPLES if ask_contracts == "v3" else "")


def prompt_veri(task, ask_contracts=False) -> list[dict]:
    user = (f"Write the following function in Veri.\n\n{task['desc']}\n\n"
            f"Start from this signature and contracts (keep them):\n```veri\n{task['header']}\n```\n\n"
            f"Examples:\n{examples_text(task)}\n\n"
            + contract_prompt_text(ask_contracts)
            + "Answer with the complete function in a single ```veri code block.")
    return [{"role": "system", "content": SYSTEM_VERI}, {"role": "user", "content": user}]


def prompt_py(task) -> list[dict]:
    req = [c[len("requires "):] for c in task["contracts"] if c.startswith("requires ")]
    ens = [c[len("ensures "):] for c in task["contracts"] if c.startswith("ensures ")]
    extra = ""
    if req:
        extra += "Preconditions (you may assume them): " + "; ".join(req) + "\n"
    if ens:
        extra += "Guarantees on the returned value `result`: " + "; ".join(ens) + "\n"
    user = (f"Write the following function in Python.\n\n{task['desc']}\n\n"
            f"Signature:\n```python\n{task['py_signature']}\n```\n{extra}\n"
            f"Examples:\n{examples_text(task)}\n\n"
            "Answer with the complete function in a single ```python code block.")
    return [{"role": "system", "content": SYSTEM_PY}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)(?:```|$)", re.S)


def extract_code(text: str, name: str) -> str | None:
    blocks = [b for _, b in FENCE.findall(text)]
    for b in blocks:
        if re.search(rf"def\s+{re.escape(name)}\s*\(", b):
            return b
    if blocks:
        return blocks[0]
    return text if "def " in text else None


# ---------------------------------------------------------------------------
# Veri grading
# ---------------------------------------------------------------------------

_header_cache: dict = {}


def task_func(task):
    if task["name"] not in _header_cache:
        prog = veri.parse(task["header"] + "\n    pass\n")
        _header_cache[task["name"]] = prog.funcs[task["name"]]
    return _header_cache[task["name"]]


def same_value(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b


def grade_veri(text: str, task, own_contracts: bool = True) -> dict:
    """Return {parse, check, n_pass, n_tests, frac, passed, errors, outcomes, reward}.

    own_contracts=False: the model's own clauses must still parse and type-check, but the tests run with the
    specification's contracts only (reward v4 grades the code and the contracts separately)."""
    n = len(task["tests"])
    res = {"parse": False, "check": False, "n_pass": 0, "n_tests": n, "frac": 0.0, "passed": False,
           "errors": [], "outcomes": [], "reward": 0.0}
    code = extract_code(text, task["name"])
    if code is None:
        res["errors"] = [{"kind": "parse_error", "line": 0, "message": "no code block found"}]
        return res
    try:
        prog = veri.parse(code)
    except veri.VeriError as e:
        res["errors"] = [e.to_dict()]
        return res
    except RecursionError:
        res["errors"] = [{"kind": "parse_error", "line": 0, "message": "nesting too deep"}]
        return res
    res["parse"] = True
    res["reward"] = 0.1
    spec = task_func(task)
    f = prog.funcs.get(task["name"])
    if f is None:
        res["errors"] = [{"kind": "signature_mismatch", "line": 0, "message": f"function '{task['name']}' is not defined"}]
        return res
    if f.params != spec.params or f.ret != spec.ret:
        res["errors"] = [{"kind": "signature_mismatch", "line": f.line,
                          "message": "signature differs from the requested one: " + task["header"].split("\n")[0]}]
        return res
    # the specification's contracts are always enforced, even if the model dropped them
    have = {c.text for c in f.contracts}
    f.contracts = f.contracts + [c for c in spec.contracts if c.text not in have]
    errs = veri.check(prog)
    if errs:
        res["errors"] = [e.to_dict() for e in errs]
        return res
    res["check"] = True
    if not own_contracts:
        f.contracts = list(spec.contracts)
    for t in task["tests"]:
        try:
            out = veri.call(prog, task["name"], veri.copyv(t["args"]), fuel=100_000)
            ok = same_value(out, t["expected"])
            res["outcomes"].append("ok" if ok else "wrong_answer")
            res["n_pass"] += ok
        except veri.VeriError as e:
            res["outcomes"].append(e.kind)
            if len(res["errors"]) < 3:
                res["errors"].append(e.to_dict())
        except RecursionError:
            res["outcomes"].append("recursion_limit")
    res["frac"] = res["n_pass"] / n
    res["passed"] = res["n_pass"] == n
    res["reward"] = 0.1 + 0.2 + 0.7 * res["frac"]
    return res


# ---------------------------------------------------------------------------
# Python grading (isolated subprocess, with timeouts)
# ---------------------------------------------------------------------------

PY_RUNNER = r'''
import json, signal, sys, copy
data = json.load(sys.stdin)
out = {"compile": None, "outcomes": []}
ns = {}
def alarm(*a):
    raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
try:
    signal.alarm(5)
    exec(compile(data["code"], "<model>", "exec"), ns)
    signal.alarm(0)
    fn = ns[data["name"]]
except BaseException as e:
    out["compile"] = type(e).__name__ + ": " + str(e)[:200]
    print(json.dumps(out)); sys.exit(0)
def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
for t in data["tests"]:
    try:
        signal.alarm(2)
        r = fn(*copy.deepcopy(t["args"]))
        signal.alarm(0)
        out["outcomes"].append("ok" if same(r, t["expected"]) else "wrong_answer")
    except TimeoutError:
        out["outcomes"].append("timeout")
    except BaseException as e:
        signal.alarm(0)
        out["outcomes"].append("exception:" + type(e).__name__)
print(json.dumps(out))
'''


def grade_py(text: str, task) -> dict:
    n = len(task["tests"])
    res = {"parse": False, "n_pass": 0, "n_tests": n, "frac": 0.0, "passed": False, "outcomes": [], "error": None}
    code = extract_code(text, task["name"])
    if code is None:
        res["error"] = "no code block found"
        return res
    payload = json.dumps({"code": code, "name": task["name"], "tests": task["tests"]})
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", PY_RUNNER], input=payload, capture_output=True,
                               text=True, timeout=60, cwd=d)
            out = json.loads(p.stdout.strip().split("\n")[-1])
        except Exception as e:  # global timeout, unreadable output...
            res["error"] = f"runner failure: {type(e).__name__}"
            return res
    if out["compile"]:
        res["error"] = out["compile"]
        res["parse"] = not out["compile"].startswith("SyntaxError")
        return res
    res["parse"] = True
    res["outcomes"] = out["outcomes"]
    res["n_pass"] = sum(o == "ok" for o in out["outcomes"])
    res["frac"] = res["n_pass"] / n
    res["passed"] = res["n_pass"] == n
    return res


def load_tasks(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tasks.json")
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Contract quality (mutation testing)
# ---------------------------------------------------------------------------

_mutants: dict | None = None
_contract_cache: dict = {}


def load_mutants() -> dict:
    global _mutants
    if _mutants is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mutants.json")) as fh:
            _mutants = json.load(fh)
    return _mutants


_wrong: dict | None = None
RESULT_RE = re.compile(r"\bresult\b")


def load_wrong_outputs() -> dict:
    global _wrong
    if _wrong is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wrong_outputs.json")
        _wrong = json.load(open(path)) if os.path.exists(path) else {}
    return _wrong


def make_stub(task, contract_lines, extra_contracts=(), helpers=None):
    """A copy of the task's function, renamed zz_stub, whose body only returns an extra argument `zz_out`.

    Calling it with (args..., v) checks the given contracts as if the function had returned v, without running
    any implementation. contract_lines are source lines (e.g. the specification's), extra_contracts are parsed
    Contract nodes (e.g. the model's own clauses). helpers may include the model's own function under the task's
    name, so that a contract calling it runs the model's code (not the stub, which has one more parameter)."""
    sig = task["header"].split("\n")[0]
    head, ret = sig.replace(f"def {task['name']}(", "def zz_stub(", 1).rsplit(")", 1)
    ret_t = ret.split("->")[1].strip().rstrip(":").strip()
    lines = [f"{head}, zz_out: {ret_t}){ret}"] + ["    " + c for c in contract_lines] + ["    return zz_out"]
    p = veri.parse("\n".join(lines))
    f = p.funcs["zz_stub"]
    f.contracts = f.contracts + list(extra_contracts)
    for n, h in (helpers or {}).items():
        p.funcs.setdefault(n, h)
    return p


def stub_accepts(stub, task, args, value) -> bool:
    try:
        veri.call(stub, "zz_stub", veri.copyv(args) + [veri.copyv(value)], fuel=50_000)
        return True
    except (veri.VeriError, RecursionError):
        return False


def grade_contracts(text: str, task) -> dict:
    """Score the contracts the model wrote ITSELF (the ones that are not copies of the specification).

    sound : with these contracts added, the reference solution still passes every test (no false alarm);
    kills : how many mutants that silently survive the specification's contracts are now caught;
    score : 0 if unsound; else kills / n_mutants; if the task has no surviving mutant, 1.0 (nothing to catch).
    Programs without contracts of their own are sound and kill nothing.

    Reward v3 (score_v3), denser and harder to game:
    n_result : own clauses that mention `result` (only these count; a clause about the inputs checks nothing);
    rejected : how many of the task's "silent wrong outputs" (data/wrong_outputs.json: mutant outputs and
               perturbed expected outputs, on concrete tests, that the specification accepts) these clauses reject;
    score_v3 : 0 if unsound or no result clause; else rejected / n_pairs (0 when the bank is empty).
    """
    muts = load_mutants().get(task["name"], [])
    bank = load_wrong_outputs().get(task["name"], [])
    res = {"valid": False, "n_own": 0, "sound": None, "kills": 0, "n_mutants": len(muts), "score": 0.0,
           "n_result": 0, "rejected": 0, "n_pairs": len(bank), "score_v3": 0.0}
    code = extract_code(text, task["name"])
    if code is None:
        return res
    try:
        prog = veri.parse(code)
    except (veri.VeriError, RecursionError):
        return res
    f = prog.funcs.get(task["name"])
    spec = task_func(task)
    if f is None or f.params != spec.params or f.ret != spec.ret:
        return res
    res["valid"] = True
    spec_texts = set(task["contracts"])
    own = [c for c in f.contracts if c.text not in spec_texts]
    res["n_own"] = len(own)
    if not own:
        res.update(sound=True, score=0.0 if muts else 1.0)
        return res
    helpers = {n: g for n, g in prog.funcs.items() if n != task["name"]}
    key = (task["name"], tuple(c.text for c in own), code if helpers else "")
    if key in _contract_cache:
        res.update(_contract_cache[key])
        return res

    def build(src):
        p = veri.parse(src)  # reference or mutant source (already carries the specification contracts)
        g = p.funcs[task["name"]]
        g.contracts = g.contracts + own
        for n, h in helpers.items():
            p.funcs.setdefault(n, h)
        return p

    out = {"sound": False, "kills": 0, "score": 0.0, "rejected": 0, "score_v3": 0.0}
    rclauses = [c for c in own if RESULT_RE.search(c.text)]
    out["n_result"] = len(rclauses)
    ref = build(task["ref_veri"])
    if not veri.check(ref):
        sound = True
        for t in task["tests"]:
            try:
                if not same_value(veri.call(ref, task["name"], veri.copyv(t["args"]), fuel=50_000), t["expected"]):
                    sound = False
            except (veri.VeriError, RecursionError):
                sound = False
            if not sound:
                break
        if sound:
            kills = 0
            for m in muts:
                p = build(m["src"])
                for i in m["revealing"]:
                    t = task["tests"][i]
                    try:
                        veri.call(p, task["name"], veri.copyv(t["args"]), fuel=50_000)
                    except (veri.VeriError, RecursionError):
                        kills += 1
                        break
            out.update(sound=True, kills=kills, score=kills / len(muts) if muts else 1.0)
            if rclauses and bank:
                spec_req = [c for c in task["contracts"] if c.startswith("requires")]
                try:
                    stub = make_stub(task, spec_req, rclauses, {**helpers, task["name"]: f})
                    rej = sum(not stub_accepts(stub, task, task["tests"][w["test"]]["args"], w["value"]) for w in bank)
                except (veri.VeriError, RecursionError):
                    rej = 0
                out.update(rejected=rej, score_v3=rej / len(bank))
    if len(_contract_cache) > 50_000:
        _contract_cache.clear()
    _contract_cache[key] = out
    res.update(out)
    return res


if __name__ == "__main__":
    # self-test: the reference solutions must get the maximum reward
    d = load_tasks()
    for t in d["train"] + d["test"]:
        g = grade_veri("```veri\n" + t["ref_veri"] + "\n```", t)
        assert g["passed"] and abs(g["reward"] - 1.0) < 1e-9, (t["name"], g["errors"])
        body_only = "```veri\n" + "\n".join(l for l in t["ref_veri"].split("\n") if not l.strip().startswith(("requires", "ensures"))) + "\n```"
        assert grade_veri(body_only, t)["passed"], t["name"]  # contracts re-injected
        gp = grade_py("```python\n" + t["ref_py"] + "\n```", t)
        assert gp["passed"], (t["name"], gp)
    # contract scoring: no own contracts; a sound and useful contract; an over-strict contract
    t = next(t for t in d["train"] + d["test"] if t["name"] == "count_occ")
    body = "\n".join(l for l in t["ref_veri"].split("\n")[1:] if not l.strip().startswith(("requires", "ensures")))
    sig = t["ref_veri"].split("\n")[0]
    none = grade_contracts(f"```veri\n{t['ref_veri']}\n```", t)
    good = grade_contracts(f"```veri\n{sig}\n    ensures result == len([x for x in xs if x == v])\n{body}\n```", t)
    bad = grade_contracts(f"```veri\n{sig}\n    ensures result > 0\n{body}\n```", t)
    print("contract scoring on count_occ:", {k: (v["sound"], v["kills"], v["n_mutants"], round(v["score"], 2)) for k, v in
                                             (("no own contracts", none), ("exact ensures", good), ("over-strict", bad))})
    assert none["score"] == 0.0 and good["sound"] and good["score"] == 1.0 and bad["sound"] is False
    vac = grade_contracts(f"```veri\n{sig}\n    ensures len(xs) >= 0\n{body}\n```", t)
    weak = grade_contracts(f"```veri\n{sig}\n    ensures 0 <= result <= len(xs)\n{body}\n```", t)
    print("reward v3 on count_occ:", {k: (v["sound"], v["n_result"], v["rejected"], v["n_pairs"], round(v["score_v3"], 2))
                                      for k, v in (("exact", good), ("vacuous", vac), ("weak", weak), ("over-strict", bad))})
    assert good["score_v3"] == 1.0 and vac["score_v3"] == 0.0 and bad["score_v3"] == 0.0 and 0 <= weak["score_v3"] < 1
    print("harness OK:", len(d["train"]) + len(d["test"]), "tasks, references score 100 % in Veri and in Python")
    print("--- example Veri prompt ---")
    for m in prompt_veri(d["test"][0]):
        print(f"[{m['role']}]\n{m['content']}\n")
    print("--- example Python prompt ---")
    for m in prompt_py(d["test"][0]):
        print(f"[{m['role']}]\n{m['content']}\n")
