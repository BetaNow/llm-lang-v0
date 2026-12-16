"""Static summaries of Veri functions: what each function can return, and which run-time errors it can raise.

    python veri.py summarize file.veri [--json out.json]

Method (sound over-approximation of the function body; contracts are not assumed except `requires`):
  * the body is executed symbolically with Z3: ints are Z3 integers, bools Z3 booleans, list[int] values Z3
    sequences that also carry a numeric interval for their elements;
  * if/else branches are merged with if-then-else terms, so loop-free code is analysed exactly;
  * loops: every variable the loop modifies is replaced by a fresh symbol, constrained by candidate invariants
    (bounds against constants, other variables, lengths and the iteration count) that are kept only if they
    hold on entry and are preserved by one iteration (Houdini). A dropped candidate is a bound widened to
    infinity. Element intervals of lists built in a loop are joined and widened to infinity after two rounds;
  * calls to non-recursive helper functions are inlined; recursive calls return a fresh value (no assumption);
  * every possible run-time error (division by zero, index out of range, negative slice bound, min/max of an
    empty list, range step 0, a callee's requires or ensures, assert) is recorded with the path condition under
    which it happens. An error is reported as possible if that condition is satisfiable.

Not modelled (documented limits): integer overflow above 10^30, execution budget (timeouts), recursion depth,
range() larger than 100,000 elements. Results are partial: they describe runs that terminate.

Verdicts of `check_ensures` against a set of `ensures` clauses:
  PROVED   every return path satisfies every clause and no run-time error is possible;
  REFUTED  Z3 found an input from the summary that violates a clause, and a concrete run on that input
           confirms a failure (so a REFUTED verdict always comes with a real failing input);
  UNKNOWN  anything else (counter-example not confirmed, solver timeout, unsupported construct).
"""
from __future__ import annotations

import copy
import json
import math
import time

import z3

import veri
from veri import (Append, Assert, Assign, BinOp, BoolLit, BoolOp, Break, Call, Compare, Comp, Continue, For, If, Index,
                  Let, ListLit, Name, Num, Pass, Return, Slice, Ternary, Unary, VeriError, While)

SEQ = z3.SeqSort(z3.IntSort())
TIMEOUT_MS = 1500
INF = math.inf
MODELLED_ERRORS = {"zero_division", "index_error", "requires_violation", "ensures_violation", "assert_violation",
                   "runtime_error"}


class Unsupported(Exception):
    pass


class Budget(Exception):
    pass


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

class LV:
    """A list[int] value: a Z3 sequence plus a sound numeric interval for its elements.
    lo = +inf and hi = -inf (bottom) means the list is known to be empty."""
    __slots__ = ("s", "lo", "hi")

    def __init__(self, s, lo=None, hi=None):
        self.s, self.lo, self.hi = s, lo, hi


def jlo(a, b):
    return None if a is None or b is None else min(a, b)


def jhi(a, b):
    return None if a is None or b is None else max(a, b)


def is_int(v):
    return isinstance(v, z3.ArithRef)


def is_bool(v):
    return isinstance(v, z3.BoolRef)


def ite(c, a, b):
    if isinstance(a, LV) and isinstance(b, LV):
        return LV(z3.If(c, a.s, b.s), jlo(a.lo, b.lo), jhi(a.hi, b.hi))
    if isinstance(a, LV) or isinstance(b, LV):
        raise Unsupported("mixed list / scalar values")
    if a.eq(b):
        return a
    return z3.If(c, a, b)


def same(a, b):
    if isinstance(a, LV):
        return isinstance(b, LV) and a.s.eq(b.s) and a.lo == b.lo and a.hi == b.hi
    return not isinstance(b, LV) and a.eq(b)


def pydiv(a, b):
    return z3.If(b > 0, a / b, (-a) / (-b))  # Python floor division (Z3 '/' is Euclidean)


def pymod(a, b):
    return a - b * pydiv(a, b)


def zmin(a, b):
    return z3.If(a <= b, a, b)


def zmax(a, b):
    return z3.If(a >= b, a, b)


def const_int(e):
    if isinstance(e, Num):
        return e.value
    if isinstance(e, Unary) and e.op == "-" and isinstance(e.operand, Num):
        return -e.operand.value
    return None


class Outcome:
    def __init__(self):
        self.normal = []      # [(pc, state)]
        self.breaks = []
        self.continues = []


# ---------------------------------------------------------------------------
# Syntactic helpers
# ---------------------------------------------------------------------------

def assigned(body) -> set:
    out = set()
    for s in body:
        if isinstance(s, (Assign, Append)):
            out.add(s.name)
        elif isinstance(s, If):
            for _, b in s.branches:
                out |= assigned(b)
            out |= assigned(s.orelse)
        elif isinstance(s, (While, For)):
            out |= assigned(s.body)
    return out


def walk(node):
    yield node
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from walk(x)
    elif hasattr(node, "__dataclass_fields__"):
        for k in node.__dataclass_fields__:
            if k != "line":
                yield from walk(getattr(node, k))


def int_literals(node) -> set:
    return {n.value for n in walk(node) if isinstance(n, Num)}


def error_sites(prog, fname) -> set:
    """Every (kind, line) a call to fname could raise, found syntactically in fname and every function it can
    reach (bodies and contracts). Used where a call is not analysed (recursion, inlining cut-off)."""
    sites, todo, seen = set(), [fname], set()
    while todo:
        g = todo.pop()
        if g in seen or g not in prog.funcs:
            continue
        seen.add(g)
        f = prog.funcs[g]
        for c in f.contracts:
            sites.add(("requires_violation" if c.kind == "requires" else "ensures_violation", c.line))
        for n in walk([f.body, [c.cond for c in f.contracts]]):
            if isinstance(n, BinOp) and n.op in ("//", "%"):
                sites.add(("zero_division", n.line))
            elif isinstance(n, (Index, Slice)):
                sites.add(("index_error", n.line))
            elif isinstance(n, Assign) and n.index is not None:
                sites.add(("index_error", n.line))
            elif isinstance(n, Assert):
                sites.add(("assert_violation", n.line))
            elif isinstance(n, Call):
                if n.func in prog.funcs:
                    todo.append(n.func)
                elif n.func in ("min", "max") and len(n.args) == 1 or n.func == "range" and len(n.args) == 3:
                    sites.add(("runtime_error", n.line))
    return sites


def recursive_functions(prog) -> set:
    graph = {n: {c.func for c in walk(f.body) if isinstance(c, Call)} & set(prog.funcs) for n, f in prog.funcs.items()}
    rec = set()
    for n in graph:
        seen, todo = set(), list(graph[n])
        while todo:
            m = todo.pop()
            if m == n:
                rec.add(n)
                break
            if m not in seen:
                seen.add(m)
                todo.extend(graph.get(m, ()))
    return rec


# ---------------------------------------------------------------------------
# The analyser
# ---------------------------------------------------------------------------

class Analyzer:
    def __init__(self, prog, time_limit=30.0, max_checks=4000):
        self.prog = prog
        self.rec = recursive_functions(prog)
        self.nfresh = 0
        self.facts = []      # true statements about the symbols (never path-specific)
        self.errors = []     # (kind, line, cond, message)
        self.sinks = []      # stack of return sinks: lists of (pc, value)
        self.inline_depth = 0
        self.deadline = time.time() + time_limit
        self.checks_left = max_checks
        self.bounds_cache = {}
        self.qcache = {}

    # --- solver ----------------------------------------------------------------
    def tick(self):
        if time.time() > self.deadline or self.checks_left <= 0:
            raise Budget("analysis budget exhausted")
        self.checks_left -= 1

    def solver(self, timeout=TIMEOUT_MS):
        self.tick()
        s = z3.Solver()
        s.set("timeout", timeout)
        s.add(*self.facts)
        return s

    def sat(self, *fs, timeout=TIMEOUT_MS):
        s = self.solver(timeout)
        s.add(*fs)
        return s.check()

    def valid(self, hyp, goal, timeout=TIMEOUT_MS) -> bool:
        return self.sat(hyp, z3.Not(goal), timeout=timeout) == z3.unsat

    def bounds(self, t, pc):
        """Sound numeric interval of int term t under pc: (lo, hi), None = unbounded or unknown,
        (inf, -inf) = unreachable."""
        if z3.is_int_value(t):
            return t.as_long(), t.as_long()
        key = (t.get_id(), pc.get_id(), len(self.facts))
        if key in self.bounds_cache:
            return self.bounds_cache[key]
        if self.sat(pc, timeout=800) == z3.unsat:
            res = (INF, -INF)
        else:
            out = []
            for minimize in (True, False):
                self.tick()
                o = z3.Optimize()
                o.set("timeout", 800)
                o.add(*[f for f in self.facts if not self.has_quant(f)])
                o.add(pc)
                h = o.minimize(t) if minimize else o.maximize(t)
                r = o.check()
                v = h.value() if r == z3.sat else None
                out.append(v.as_long() if v is not None and z3.is_int_value(v) else None)
            res = (out[0], out[1])
            # the optimum is only trusted if Z3 confirms nothing lies beyond it
            if res[0] is not None and self.sat(pc, t < res[0], timeout=800) != z3.unsat:
                res = (None, res[1])
            if res[1] is not None and self.sat(pc, t > res[1], timeout=800) != z3.unsat:
                res = (res[0], None)
        self.bounds_cache[key] = res
        return res

    def has_quant(self, f):
        key = f.get_id()
        if key not in self.qcache:
            todo, found = [f], False
            while todo and not found:
                g = todo.pop()
                if z3.is_quantifier(g):
                    found = True
                elif z3.is_app(g):
                    todo.extend(g.children())
            self.qcache[key] = found
        return self.qcache[key]

    # --- bookkeeping -------------------------------------------------------------
    def fresh_int(self, tag="t"):
        self.nfresh += 1
        return z3.Int(f"_{tag}{self.nfresh}")

    def fresh_bool(self, tag="b"):
        self.nfresh += 1
        return z3.Bool(f"_{tag}{self.nfresh}")

    def fresh_seq(self, tag="l"):
        self.nfresh += 1
        return z3.Const(f"_{tag}{self.nfresh}", SEQ)

    def bound_var(self, tag="q"):
        self.nfresh += 1
        return z3.Int(f"_{tag}{self.nfresh}")

    def fresh_like(self, v, tag="h"):
        if isinstance(v, LV):
            return LV(self.fresh_seq(tag), v.lo, v.hi)
        if is_bool(v):
            return self.fresh_bool(tag)
        return self.fresh_int(tag)

    def fresh_of_type(self, ty, tag="r"):
        if ty == veri.INT:
            return self.fresh_int(tag)
        if ty == veri.BOOL:
            return self.fresh_bool(tag)
        if ty == ("list", veri.INT):
            return LV(self.fresh_seq(tag))
        raise Unsupported(f"type {veri.tstr(ty)}")

    def err(self, kind, line, cond, msg):
        self.errors.append((kind, line, cond, msg))

    def snapshot(self):
        return len(self.facts), len(self.errors), [len(s) for s in self.sinks]

    def restore(self, snap):
        nf, ne, ns = snap
        del self.facts[nf:]
        del self.errors[ne:]
        for s, n in zip(self.sinks, ns):
            del s[n:]
        self.bounds_cache = {}

    def elem_fact(self, lv, idx, t, pc):
        """t == lv.s[idx]: record the element interval for in-range reads. The interval of lv is only known
        on the path where lv was built, so the fact is guarded by pc."""
        inr = z3.And(pc, idx >= 0, idx < z3.Length(lv.s))
        if lv.lo == INF:
            self.facts.append(z3.Not(inr))
            return
        parts = []
        if lv.lo is not None:
            parts.append(t >= lv.lo)
        if lv.hi is not None:
            parts.append(t <= lv.hi)
        if parts:
            self.facts.append(z3.Implies(inr, z3.And(*parts)))

    def bound_facts(self, x, lo, hi):
        if lo == INF:
            return [z3.BoolVal(False)]
        out = []
        if lo is not None:
            out.append(x >= lo)
        if hi is not None:
            out.append(x <= hi)
        return out

    # --- expressions -------------------------------------------------------------
    def ev(self, e, st, pc):
        if isinstance(e, Num):
            return z3.IntVal(e.value)
        if isinstance(e, BoolLit):
            return z3.BoolVal(e.value)
        if isinstance(e, Name):
            if e.id not in st:
                raise Unsupported(f"unbound name {e.id}")
            return st[e.id]
        if isinstance(e, ListLit):
            vals = [self.ev(x, st, pc) for x in e.elts]
            if not vals:
                return LV(z3.Empty(SEQ), INF, -INF)
            if not all(is_int(v) for v in vals):
                raise Unsupported("list literal of non-int values")
            lo, hi = INF, -INF
            for v in vals:
                a, b = self.bounds(v, pc)
                lo, hi = jlo(lo, a), jhi(hi, b)
            s = z3.Unit(vals[0]) if len(vals) == 1 else z3.Concat(*[z3.Unit(v) for v in vals])
            return LV(s, lo, hi)
        if isinstance(e, Comp):
            return self.comp_list(e, st, pc)
        if isinstance(e, BinOp):
            a = self.ev(e.left, st, pc)
            b = self.ev(e.right, st, pc)
            if isinstance(a, LV) or isinstance(b, LV):
                if e.op != "+" or not (isinstance(a, LV) and isinstance(b, LV)):
                    raise Unsupported("list arithmetic")
                return LV(z3.Concat(a.s, b.s), jlo(a.lo, b.lo), jhi(a.hi, b.hi))
            if e.op == "+":
                return a + b
            if e.op == "-":
                return a - b
            if e.op == "*":
                return a * b
            self.err("zero_division", e.line, z3.And(pc, b == 0), f"'{e.op}' by zero")
            return pydiv(a, b) if e.op == "//" else pymod(a, b)
        if isinstance(e, Unary):
            v = self.ev(e.operand, st, pc)
            return z3.Not(v) if e.op == "not" else -v
        if isinstance(e, BoolOp):
            a = self.ev(e.left, st, pc)
            if e.op == "and":
                return z3.And(a, self.ev(e.right, st, z3.And(pc, a)))
            return z3.Or(a, self.ev(e.right, st, z3.And(pc, z3.Not(a))))
        if isinstance(e, Compare):
            a = self.ev(e.first, st, pc)
            conds, cur = [], pc
            for op, rx in zip(e.ops, e.rest):
                b = self.ev(rx, st, cur)
                c = self.cmp(op, a, b)
                conds.append(c)
                cur = z3.And(cur, c)
                a = b
            return conds[0] if len(conds) == 1 else z3.And(*conds)
        if isinstance(e, Ternary):
            c = self.ev(e.cond, st, pc)
            t = self.ev(e.then, st, z3.And(pc, c))
            f = self.ev(e.orelse, st, z3.And(pc, z3.Not(c)))
            return ite(c, t, f)
        if isinstance(e, Index):
            lst = self.ev(e.target, st, pc)
            i = self.ev(e.index, st, pc)
            if not isinstance(lst, LV):
                raise Unsupported("indexing a non-list")
            n = z3.Length(lst.s)
            self.err("index_error", e.line, z3.And(pc, z3.Or(i < 0, i >= n)), "index out of range")
            t = lst.s[i]
            self.elem_fact(lst, i, t, pc)
            return t
        if isinstance(e, Slice):
            lst = self.ev(e.target, st, pc)
            if not isinstance(lst, LV):
                raise Unsupported("slicing a non-list")
            n = z3.Length(lst.s)
            lo = z3.IntVal(0) if e.lo is None else self.ev(e.lo, st, pc)
            hi = n if e.hi is None else self.ev(e.hi, st, pc)
            self.err("index_error", e.line, z3.And(pc, z3.Or(lo < 0, hi < 0)), "negative slice bound")
            lo2, hi2 = zmin(lo, n), zmin(hi, n)
            return LV(z3.SubSeq(lst.s, lo2, zmax(hi2 - lo2, 0)), lst.lo, lst.hi)
        if isinstance(e, Call):
            return self.call(e, st, pc)
        raise Unsupported(type(e).__name__)

    def cmp(self, op, a, b):
        if op in ("in", "not in"):
            if not isinstance(b, LV) or not is_int(a):
                raise Unsupported("'in' on a non-int list")
            c = z3.Contains(b.s, z3.Unit(a))
            return c if op == "in" else z3.Not(c)
        if isinstance(a, LV) or isinstance(b, LV):
            if not (isinstance(a, LV) and isinstance(b, LV)) or op not in ("==", "!="):
                raise Unsupported("list comparison")
            return a.s == b.s if op == "==" else a.s != b.s
        return {"==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b, "<=": lambda: a <= b,
                ">": lambda: a > b, ">=": lambda: a >= b}[op]()

    # --- iterables (for loops and comprehensions) ------------------------------------
    def iterable(self, it, st, pc):
        """-> (n, elem(idx) -> int term, (lo, hi) element interval)"""
        if isinstance(it, Call) and it.func == "range" and it.func not in self.prog.funcs:
            args = [self.ev(a, st, pc) for a in it.args]
            step_c = 1 if len(args) < 3 else const_int(it.args[2])
            if step_c is None or step_c == 0:
                lv = self.range_value(it, args, pc)
                return z3.Length(lv.s), (lambda i, s=lv.s: s[i]), (lv.lo, lv.hi)
            a, b = (z3.IntVal(0), args[0]) if len(args) == 1 else (args[0], args[1])
            n = self.range_len(a, b, step_c)
            lo, hi = self.range_bounds(a, b, step_c, pc)
            return n, (lambda i, a=a, sc=step_c: a + sc * i), (lo, hi)
        v = self.ev(it, st, pc)
        if not isinstance(v, LV):
            raise Unsupported("iterating over a non-list")
        return z3.Length(v.s), (lambda i, s=v.s: s[i]), (v.lo, v.hi)

    @staticmethod
    def range_len(a, b, step):
        if step > 0:
            return z3.If(b > a, (b - a + step - 1) / step, 0)
        return z3.If(a > b, (a - b + (-step) - 1) / (-step), 0)

    def range_bounds(self, a, b, step, pc):
        if step > 0:
            lo, _ = self.bounds(a, pc)
            _, hi = self.bounds(b - 1, pc)
        else:
            lo, _ = self.bounds(b + 1, pc)
            _, hi = self.bounds(a, pc)
        if lo == INF or hi == -INF:
            return INF, -INF
        return lo, hi

    def range_value(self, call, args, pc):
        step_c = 1
        if len(args) == 3:
            step_c = const_int(call.args[2])
            if step_c is None or step_c == 0:
                self.err("runtime_error", call.line, z3.And(pc, args[2] == 0), "range() step must not be zero")
            if step_c is None:
                return LV(self.fresh_seq("rg"))
            if step_c == 0:
                return LV(z3.Empty(SEQ), INF, -INF)
        a, b = (z3.IntVal(0), args[0]) if len(args) == 1 else (args[0], args[1])
        n = self.range_len(a, b, step_c)
        r, i = self.fresh_seq("rg"), self.bound_var()
        self.facts.append(z3.Length(r) == n)
        self.facts.append(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < n), r[i] == a + step_c * i)))
        lo, hi = self.range_bounds(a, b, step_c, pc)
        return LV(r, lo, hi)

    def comp_env(self, e, st, pc):
        n, elem, (lo, hi) = self.iterable(e.it, st, pc)
        x, j = self.fresh_int("x"), self.fresh_int("j")
        dom = z3.And(j >= 0, j < n, x == elem(j), *self.bound_facts(x, lo, hi))
        st2 = dict(st)
        st2[e.var] = x
        return n, elem, x, z3.And(pc, dom), st2

    def comp_list(self, e, st, pc):
        n, elem, x, pcx, st2 = self.comp_env(e, st, pc)
        before = self.nfresh
        cond = None if e.cond is None else self.ev(e.cond, st2, pcx)
        pce = pcx if cond is None else z3.And(pcx, cond)
        v = self.ev(e.elt, st2, pce)
        if not is_int(v):
            raise Unsupported("list comprehension of non-int values")
        lo, hi = self.bounds(v, pce)
        r = self.fresh_seq("c")
        if cond is None and self.nfresh == before:
            i = self.bound_var()
            self.facts.append(z3.Length(r) == n)
            self.facts.append(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < n), r[i] == z3.substitute(v, (x, elem(i))))))
        else:
            self.facts.append(z3.Length(r) <= n)
        return LV(r, lo, hi)

    def quantified(self, kind, e, st, pc):
        n, elem, x, pcx, st2 = self.comp_env(e, st, pc)
        before = self.nfresh
        cond = None if e.cond is None else self.ev(e.cond, st2, pcx)
        pce = pcx if cond is None else z3.And(pcx, cond)
        v = self.ev(e.elt, st2, pce)
        if not is_bool(v):
            raise Unsupported(f"{kind}() of non-bool values")
        if self.nfresh != before:
            return self.fresh_bool("q")  # the body introduced abstractions: no precise meaning
        body = v if cond is None else (z3.Implies(cond, v) if kind == "all" else z3.And(cond, v))
        i = self.bound_var()
        inst = z3.substitute(body, (x, elem(i)))
        rng = z3.And(i >= 0, i < n)
        if kind == "all":
            return z3.ForAll([i], z3.Implies(rng, inst))
        return z3.Exists([i], z3.And(rng, inst))

    # --- calls ----------------------------------------------------------------------
    def call(self, e, st, pc):
        name = e.func
        if name in self.prog.funcs:
            return self.call_user(e, [self.ev(a, st, pc) for a in e.args], pc)
        if name in ("all", "any"):
            if len(e.args) == 1 and isinstance(e.args[0], Comp):
                return self.quantified(name, e.args[0], st, pc)
            raise Unsupported(f"{name}() of a list[bool] value")
        if name == "range":
            return self.range_value(e, [self.ev(a, st, pc) for a in e.args], pc)
        args = [self.ev(a, st, pc) for a in e.args]
        if name == "len":
            return z3.Length(args[0].s)
        if name == "abs":
            a = args[0]
            return z3.If(a < 0, -a, a)
        if name in ("min", "max"):
            if len(args) == 1:
                lv = args[0]
                n = z3.Length(lv.s)
                self.err("runtime_error", e.line, z3.And(pc, n == 0), f"{name}() of an empty list")
                m, j, i = self.fresh_int("m"), self.fresh_int("j"), self.bound_var()
                self.facts.append(z3.Implies(n > 0, z3.And(j >= 0, j < n, m == lv.s[j])))
                self.elem_fact(lv, j, m, pc)
                rel = (lambda a, b: a >= b) if name == "min" else (lambda a, b: a <= b)
                self.facts.append(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < n), rel(lv.s[i], m))))
                return m
            out = args[0]
            for a in args[1:]:
                out = zmin(out, a) if name == "min" else zmax(out, a)
            return out
        if name == "sum":
            lv = args[0]
            t, n = self.fresh_int("sum"), z3.Length(lv.s)
            self.facts.append(z3.Implies(n == 0, t == 0))
            if lv.lo == INF:
                self.facts.append(z3.Implies(pc, t == 0))
            else:
                if lv.lo is not None:
                    self.facts.append(z3.Implies(pc, t >= lv.lo * n))
                if lv.hi is not None:
                    self.facts.append(z3.Implies(pc, t <= lv.hi * n))
            return t
        if name in ("sorted", "reversed"):
            lv = args[0]
            r, n, i = self.fresh_seq("s"), z3.Length(lv.s), self.bound_var()
            self.facts.append(z3.Length(r) == n)
            if name == "reversed":
                self.facts.append(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < n), r[i] == lv.s[n - 1 - i])))
            else:
                self.facts.append(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < n - 1), r[i] <= r[i + 1])))
            return LV(r, lv.lo, lv.hi)
        raise Unsupported(f"builtin {name}")

    def call_user(self, e, args, pc):
        f = self.prog.funcs[e.func]
        env = {pn: a for (pn, _), a in zip(f.params, args)}
        reqs = []
        for c in f.contracts:
            if c.kind == "requires":
                r = self.ev(c.cond, env, pc)
                self.err("requires_violation", c.line, z3.And(pc, z3.Not(r)), f"precondition of '{f.name}'")
                reqs.append(r)
        pc2 = z3.And(pc, *reqs)
        if e.func in self.rec or self.inline_depth >= 3:
            # not analysed: any error that the callee (or what it calls) can raise is possible here
            for kind, line in sorted(error_sites(self.prog, e.func)):
                self.err(kind, line, pc2, f"inside the call to '{f.name}' (not analysed)")
            return self.fresh_of_type(f.ret, "rec")
        self.inline_depth += 1
        self.sinks.append([])
        try:
            self.exec_block(f.body, dict(env), pc2)
            rets = self.sinks[-1]
        finally:
            self.sinks.pop()
            self.inline_depth -= 1
        if not rets:
            return self.fresh_of_type(f.ret, "dead")
        for c in f.contracts:
            if c.kind == "ensures":
                for rpc, v in rets:
                    ok = self.ev(c.cond, {**env, "result": v}, rpc)
                    self.err("ensures_violation", c.line, z3.And(rpc, z3.Not(ok)), f"postcondition of '{f.name}'")
        val = rets[-1][1]
        for rpc, v in reversed(rets[:-1]):
            val = ite(rpc, v, val)
        return val

    # --- statements -------------------------------------------------------------------
    def exec_block(self, body, st, pc) -> Outcome:
        out = Outcome()
        cur = [(pc, st)]
        for s in body:
            if not cur:
                break
            pc_c, st_c = self.merge(cur)
            o = self.stmt(s, st_c, pc_c)
            out.breaks += o.breaks
            out.continues += o.continues
            cur = o.normal
        out.normal = cur
        return out

    @staticmethod
    def merge(paths):
        if len(paths) == 1:
            return paths[0]
        pcs = [p for p, _ in paths]
        keys = set(paths[0][1])
        for _, s in paths[1:]:
            keys &= set(s)
        st = {}
        for k in keys:
            vals = [s[k] for _, s in paths]
            v = vals[-1]
            for p, w in zip(reversed(pcs[:-1]), reversed(vals[:-1])):
                v = v if same(w, v) else ite(p, w, v)
            st[k] = v
        return z3.Or(*pcs), st

    def stmt(self, s, st, pc) -> Outcome:
        o = Outcome()
        if isinstance(s, Let):
            st = dict(st)
            st[s.name] = self.ev(s.value, st, pc)
            o.normal = [(pc, st)]
        elif isinstance(s, Assign):
            v = self.ev(s.value, st, pc)
            st = dict(st)
            if s.index is None:
                st[s.name] = v
            else:
                lst = st[s.name]
                i = self.ev(s.index, st, pc)
                if not isinstance(lst, LV) or not is_int(v):
                    raise Unsupported("indexed assignment")
                n = z3.Length(lst.s)
                self.err("index_error", s.line, z3.And(pc, z3.Or(i < 0, i >= n)), "index out of range")
                new = z3.Concat(z3.SubSeq(lst.s, 0, i), z3.Unit(v), z3.SubSeq(lst.s, i + 1, n - i - 1))
                lo, hi = self.bounds(v, pc)
                st[s.name] = LV(new, jlo(lst.lo, lo), jhi(lst.hi, hi))
            o.normal = [(pc, st)]
        elif isinstance(s, Append):
            v = self.ev(s.value, st, pc)
            lst = st[s.name]
            if not isinstance(lst, LV) or not is_int(v):
                raise Unsupported("append of a non-int")
            lo, hi = self.bounds(v, pc)
            st = dict(st)
            st[s.name] = LV(z3.Concat(lst.s, z3.Unit(v)), jlo(lst.lo, lo), jhi(lst.hi, hi))
            o.normal = [(pc, st)]
        elif isinstance(s, If):
            rest = pc
            for cond, body in s.branches:
                c = self.ev(cond, st, rest)
                sub = self.exec_block(body, dict(st), z3.And(rest, c))
                o.normal += sub.normal
                o.breaks += sub.breaks
                o.continues += sub.continues
                rest = z3.And(rest, z3.Not(c))
            sub = self.exec_block(s.orelse, dict(st), rest)
            o.normal += sub.normal
            o.breaks += sub.breaks
            o.continues += sub.continues
            o.normal = [(p, {k: v for k, v in x.items() if k in st}) for p, x in o.normal]
        elif isinstance(s, (While, For)):
            o = self.loop(s, st, pc)
        elif isinstance(s, Return):
            self.sinks[-1].append((pc, self.ev(s.value, st, pc)))
        elif isinstance(s, Assert):
            c = self.ev(s.cond, st, pc)
            self.err("assert_violation", s.line, z3.And(pc, z3.Not(c)), "assertion failed")
            o.normal = [(z3.And(pc, c), st)]
        elif isinstance(s, Break):
            o.breaks = [(pc, st)]
        elif isinstance(s, Continue):
            o.continues = [(pc, st)]
        elif isinstance(s, Pass):
            o.normal = [(pc, st)]
        else:
            raise Unsupported(type(s).__name__)
        return o

    # --- loops ----------------------------------------------------------------------
    def loop(self, s, st, pc) -> Outcome:
        mod = sorted(v for v in assigned(s.body) if v in st and not (isinstance(s, For) and v == s.var))
        entry = {v: st[v] for v in mod}
        k = self.fresh_int("k")
        if isinstance(s, For):
            n, elem, ebounds = self.iterable(s.it, st, pc)
        else:
            n, elem, ebounds = None, None, None
        H = {v: self.fresh_like(entry[v], "h") for v in mod}
        sub_entry = [(self.sym(H[v]), self.sym(entry[v])) for v in mod] + [(k, z3.IntVal(0))]
        cands = self.houdini_filter(pc, self.candidates(mod, entry, H, k, n, st, s), sub_entry)
        converged = False
        for rnd in range(10):
            snap = self.snapshot()
            kept, newb = self.iteration(s, st, pc, H, k, n, elem, ebounds, cands, mod)
            self.restore(snap)
            changed = False
            for v, (lo, hi) in newb.items():
                clo, chi = H[v].lo, H[v].hi
                nlo, nhi = jlo(clo, lo), jhi(chi, hi)
                if (nlo, nhi) != (clo, chi):
                    changed = True
                    if rnd >= 2:  # widening: a bound that keeps moving goes to infinity
                        nlo = None if nlo != clo else nlo
                        nhi = None if nhi != chi else nhi
                    H[v] = LV(H[v].s, nlo, nhi)
            if changed:
                cands = self.houdini_filter(pc, self.candidates(mod, entry, H, k, n, st, s), sub_entry)
                continue
            if len(kept) == len(cands):
                converged = True
                break
            cands = kept
        if not converged:  # keep no invariant at all (sound)
            cands = []
            for v in mod:
                if isinstance(H[v], LV):
                    H[v] = LV(H[v].s, None, None)
        # final run of the body under the invariant; its facts, errors and returns are kept
        head = self.head_pc(pc, cands, k, n)
        st_h = dict(st)
        st_h.update(H)
        guard, body_st = self.enter(s, st_h, head, k, n, elem, ebounds)
        sub = self.exec_block(s.body, body_st, z3.And(head, guard))
        o = Outcome()
        o.normal = [(z3.And(head, z3.Not(guard)), {kk: vv for kk, vv in st_h.items() if kk in st})]
        o.normal += [(p, {kk: vv for kk, vv in x.items() if kk in st}) for p, x in sub.breaks]
        return o

    @staticmethod
    def sym(v):
        return v.s if isinstance(v, LV) else v

    @staticmethod
    def head_pc(pc, cands, k, n):
        parts = [pc, k >= 0] + [c for c, _ in cands]
        if n is not None:
            parts.append(k <= n)
        return z3.And(*parts)

    def enter(self, s, st_h, head, k, n, elem, ebounds):
        """Loop guard and body state at the head of an arbitrary iteration."""
        if isinstance(s, For):
            x = self.fresh_int("x")
            inr = z3.And(head, k >= 0, k < n)
            self.facts.append(z3.Implies(inr, x == elem(k)))
            bf = self.bound_facts(x, *ebounds)
            if bf:
                self.facts.append(z3.Implies(inr, z3.And(*bf)))
            body_st = dict(st_h)
            body_st[s.var] = x
            return k < n, body_st
        return self.ev(s.cond, st_h, head), st_h

    def iteration(self, s, st, pc, H, k, n, elem, ebounds, cands, mod):
        head = self.head_pc(pc, cands, k, n)
        st_h = dict(st)
        st_h.update(H)
        guard, body_st = self.enter(s, st_h, head, k, n, elem, ebounds)
        self.sinks.append([])
        try:
            sub = self.exec_block(s.body, body_st, z3.And(head, guard))
        finally:
            self.sinks.pop()
        ends = sub.normal + sub.continues
        if not ends:
            return list(cands), {}
        pe, se = self.merge(ends)
        newb = {v: (se[v].lo, se[v].hi) for v in mod if isinstance(se[v], LV)}
        subst = [(self.sym(H[v]), self.sym(se[v])) for v in mod] + [(k, k + 1)]
        return self.houdini_filter(pe, cands, subst), newb

    def candidates(self, mod, entry, H, k, n, st, s):
        """Candidate invariants over the havoc symbols H and the iteration count k: [(formula, label)]."""
        consts = sorted({0, 1, -1} | int_literals(s), key=abs)[:8]
        qs, bools = [], []
        for v in mod:
            h, e = H[v], entry[v]
            if isinstance(h, LV):
                qs.append((z3.Length(h.s), z3.Length(e.s), f"len({v})"))
            elif is_bool(h):
                bools.append((h, e, v))
            else:
                qs.append((h, e, v))
        refs = []
        for name, val in st.items():
            if name in mod:
                continue
            if isinstance(val, LV):
                refs.append(z3.Length(val.s))
            elif is_int(val):
                refs.append(val)
        if n is not None:
            refs.append(n)
        out = []
        for h, e, name in qs:
            out += [(h >= e, f"{name} >= entry"), (h <= e, f"{name} <= entry"),
                    (h == e + k, f"{name} == entry + k"), (h == e - k, f"{name} == entry - k"),
                    (h <= e + k, f"{name} <= entry + k"), (h >= e - k, f"{name} >= entry - k")]
            for c in consts:
                out += [(h >= c, f"{name} >= {c}"), (h <= c, f"{name} <= {c}")]
            for r in refs:
                out += [(h <= r, f"{name} <= ref"), (h >= r, f"{name} >= ref"),
                        (h <= r + 1, f"{name} <= ref + 1"), (h >= r - 1, f"{name} >= ref - 1")]
            for h2, _, name2 in qs:
                if name2 != name:
                    out += [(h <= h2, f"{name} <= {name2}"), (h >= h2, f"{name} >= {name2}"),
                            (h <= h2 + 1, f"{name} <= {name2} + 1")]
        for h, e, name in bools:
            out += [(h == e, f"{name} == entry"), (h, name), (z3.Not(h), f"not {name}")]
        return out

    def houdini_filter(self, hyp, cands, subst):
        """Keep the candidates c such that hyp => c[subst] is valid."""
        inst = [(c, lab, z3.substitute(c, *subst) if subst else c) for c, lab in cands]
        remaining = inst
        while remaining:
            s = self.solver()
            s.add(hyp)
            s.add(z3.Not(z3.And(*[i for _, _, i in remaining])))
            r = s.check()
            if r == z3.unsat:
                break
            if r == z3.sat:
                m = s.model()
                nxt = [x for x in remaining if z3.is_true(m.eval(x[2], model_completion=True))]
                if len(nxt) < len(remaining):
                    remaining = nxt
                    continue
            # unknown, or a model that does not decide: check one by one
            remaining = [x for x in remaining if self.valid(hyp, x[2], timeout=400)]
            break
        return [(c, lab) for c, lab, _ in remaining]


# ---------------------------------------------------------------------------
# Function summaries
# ---------------------------------------------------------------------------

def param_symbol(name, ty):
    if ty == veri.INT:
        return z3.Int(name)
    if ty == veri.BOOL:
        return z3.Bool(name)
    if ty == ("list", veri.INT):
        return LV(z3.Const(name, SEQ))
    raise Unsupported(f"parameter type {veri.tstr(ty)}")


def seq_value(model, s):
    n = model.eval(z3.Length(s), model_completion=True).as_long()
    return [model.eval(s[i], model_completion=True).as_long() for i in range(n)]


def concrete(v):
    if isinstance(v, bool):
        return z3.BoolVal(v)
    if isinstance(v, int):
        return z3.IntVal(v)
    if isinstance(v, list):
        if not v:
            return z3.Empty(SEQ)
        return z3.Unit(z3.IntVal(v[0])) if len(v) == 1 else z3.Concat(*[z3.Unit(z3.IntVal(x)) for x in v])
    raise TypeError(v)


class Summary:
    """Analysis of one function of a program.

    assume_requires: the `requires` clauses assumed at entry (default: all of the function's own). Any other
    `requires` of the function is reported as a possible requires_violation at entry."""

    def __init__(self, prog, fname, assume_requires=None, time_limit=30.0):
        self.prog, self.fname = prog, fname
        self.f = f = prog.funcs[fname]
        self.status, self.reason = "ok", ""
        self.az = az = Analyzer(prog, time_limit=time_limit)
        self.returns = []
        az.sinks.append([])
        try:
            self.params = {pn: param_symbol(pn, pt) for pn, pt in f.params}
            req_nodes = [c for c in f.contracts if c.kind == "requires"]
            if assume_requires is None:
                assume_requires = req_nodes
            assumed_txt = {c.text for c in assume_requires}
            for c in assume_requires:
                az.facts.append(az.ev(c.cond, dict(self.params), z3.BoolVal(True)))
            own = []
            for c in req_nodes:
                if c.text not in assumed_txt:  # the program's own extra precondition can fail at entry
                    r = az.ev(c.cond, dict(self.params), z3.BoolVal(True))
                    az.err("requires_violation", c.line, z3.Not(r), f"precondition of '{fname}'")
                    own.append(r)
            pc0 = z3.And(*own) if own else z3.BoolVal(True)
            az.exec_block(f.body, dict(self.params), pc0)
        except Unsupported as e:
            self.status, self.reason = "unsupported", str(e)
        except Budget as e:
            self.status, self.reason = "budget", str(e)
        except (z3.Z3Exception, RecursionError) as e:
            self.status, self.reason = "unsupported", f"{type(e).__name__}: {e}"
        self.returns = az.sinks.pop()
        az.deadline = time.time() + time_limit  # fresh budget for the queries below
        az.checks_left = 4000

    # --- queries --------------------------------------------------------------------
    def _solver(self, timeout=TIMEOUT_MS):
        s = z3.Solver()
        s.set("timeout", timeout)
        s.add(*self.az.facts)
        return s

    def result_info(self):
        az, ty = self.az, self.f.ret
        if not self.returns:
            return {"type": veri.tstr(ty), "reachable": False}
        if ty == veri.BOOL:
            vals = set()
            for pc, v in self.returns:
                for b in (True, False):
                    s = self._solver()
                    s.add(pc, v == b)
                    if s.check() != z3.unsat:
                        vals.add(b)
            return {"type": "bool", "values": sorted(vals)}
        if ty == veri.INT:
            lo, hi = INF, -INF
            for pc, v in self.returns:
                a, b = az.bounds(v, pc)
                lo, hi = jlo(lo, a), jhi(hi, b)
            return {"type": "int", "range": [lo, hi]}
        llo, lhi, elo, ehi = INF, -INF, INF, -INF
        for pc, v in self.returns:
            a, b = az.bounds(z3.Length(v.s), pc)
            llo, lhi = jlo(llo, a), jhi(lhi, b)
            elo, ehi = jlo(elo, v.lo), jhi(ehi, v.hi)
        return {"type": "list[int]", "len": [llo, lhi], "elements": [elo, ehi]}

    def relations(self):
        """Simple proven facts relating the result to the parameters."""
        if not self.returns:
            return []
        ty = self.f.ret
        refs = []
        for pn, pt in self.f.params:
            v = self.params[pn]
            if isinstance(v, LV):
                refs.append((f"len({pn})", z3.Length(v.s)))
            elif pt == veri.INT:
                refs.append((pn, v))
        if ty == veri.INT:
            res, lhs = list(self.returns), "result"
        elif ty == ("list", veri.INT):
            res, lhs = [(pc, z3.Length(v.s)) for pc, v in self.returns], "len(result)"
        else:
            return []
        out = []
        try:
            for name, r in refs:
                for op, mk in (("==", lambda a, b: a == b), ("<=", lambda a, b: a <= b), (">=", lambda a, b: a >= b)):
                    if all(self.az.valid(pc, mk(v, r)) for pc, v in res):
                        out.append(f"{lhs} {op} {name}")
                        if op == "==":
                            break
            if ty == ("list", veri.INT):
                for pn, pt in self.f.params:
                    if pt == ("list", veri.INT) and all(self.az.valid(pc, v.s == self.params[pn].s)
                                                        for pc, v in self.returns):
                        out.append(f"result == {pn}")
        except Budget:
            pass
        return out

    def witness(self, cond, timeout=TIMEOUT_MS):
        """A concrete argument list satisfying cond (small values first), or None."""
        for small in (True, False):
            s = self._solver(timeout)
            s.add(cond)
            if small:
                for pn, v in self.params.items():
                    if isinstance(v, LV):
                        i = z3.Int("_wi")
                        s.add(z3.Length(v.s) <= 6)
                        s.add(z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < z3.Length(v.s)),
                                                         z3.And(v.s[i] >= -20, v.s[i] <= 20))))
                    elif is_int(v):
                        s.add(v >= -50, v <= 50)
            if s.check() == z3.sat:
                m = s.model()
                try:
                    args = []
                    for pn, _ in self.f.params:
                        v = self.params[pn]
                        if isinstance(v, LV):
                            args.append(seq_value(m, v.s))
                        elif is_bool(v):
                            args.append(z3.is_true(m.eval(v, model_completion=True)))
                        else:
                            args.append(m.eval(v, model_completion=True).as_long())
                    return args
                except (AttributeError, z3.Z3Exception):
                    continue
        return None

    def possible_errors(self, confirm=True):
        """[{kind, line, message, status, condition, example, confirmed}], one per (kind, line, message)."""
        if self.status != "ok":
            return []
        groups = {}
        for kind, line, cond, msg in self.az.errors:
            groups.setdefault((kind, line, msg), []).append(cond)
        out = []
        for (kind, line, msg), conds in sorted(groups.items(), key=lambda x: (x[0][1], x[0][0])):
            cond = z3.Or(*conds) if len(conds) > 1 else conds[0]
            s = self._solver()
            s.add(cond)
            r = s.check()
            if r == z3.unsat:
                continue
            item = {"kind": kind, "line": line, "message": msg, "status": "possible" if r == z3.sat else "unknown",
                    "condition": cond_text(cond), "example": None, "confirmed": None}
            ex = self.witness(cond)
            if ex is not None:
                item["example"] = dict(zip([p for p, _ in self.f.params], ex))
                if confirm:
                    item["confirmed"] = run_kind(self.prog, self.fname, ex) == (kind, line)
            out.append(item)
        return out

    def check_ensures(self, clauses, run_prog=None, tries=3):
        """Does every return path satisfy the clauses (Contract nodes)? -> {verdict, clauses, counterexample}.
        A counter-example is only reported if running run_prog on it really fails."""
        if self.status != "ok":
            return {"verdict": "UNKNOWN", "reason": self.reason or self.status}
        run_prog = run_prog or self.prog
        az = self.az
        per, refuted = [], None
        for c in clauses:
            failing, status = [], "proved"
            try:
                for pc, v in self.returns:
                    st2 = dict(self.params)
                    st2["result"] = v
                    nerr = len(az.errors)
                    ok = az.ev(c.cond, st2, pc)
                    del az.errors[nerr:]
                    s = self._solver()
                    s.add(pc, z3.Not(ok))
                    r = s.check()
                    if r == z3.sat:
                        failing.append(z3.And(pc, z3.Not(ok)))
                        status = "violable"
                    elif r == z3.unknown and status == "proved":
                        status = "unknown"
            except (Unsupported, Budget, z3.Z3Exception):
                status = "unknown"
            if failing and refuted is None:
                cond = z3.Or(*failing)
                for _ in range(tries):
                    ex = self.witness(cond)
                    if ex is None:
                        break
                    outcome = run_outcome(run_prog, self.fname, ex)
                    if outcome["kind"] in MODELLED_ERRORS - {"requires_violation"} or \
                            (outcome["kind"] == "requires_violation" and outcome.get("line") != self.f.line
                             and outcome.get("line") not in self.entry_requires_lines()):
                        refuted = {"clause": c.text, "args": ex, "outcome": outcome}
                        break
                    cond = z3.And(cond, z3.Not(self.args_equal(ex)))
            per.append({"clause": c.text, "status": status})
        errors = self.possible_errors(confirm=False)
        if refuted is not None:
            verdict = "REFUTED"
        elif per and all(p["status"] == "proved" for p in per) and not errors:
            verdict = "PROVED"
        else:
            verdict = "UNKNOWN"
        return {"verdict": verdict, "clauses": per, "counterexample": refuted, "possible_errors": len(errors)}

    def entry_requires_lines(self):
        return {c.line for c in self.f.contracts if c.kind == "requires"}

    def args_equal(self, ex):
        parts = []
        for (pn, _), val in zip(self.f.params, ex):
            v = self.params[pn]
            parts.append((v.s if isinstance(v, LV) else v) == concrete(val))
        return z3.And(*parts) if parts else z3.BoolVal(True)

    def admits(self, args, result=None, error=None, timeout=5000):
        """Soundness check for one concrete run: is (args -> result) or (args -> error (kind, line)) inside the
        summary? Returns True / False / None (solver unknown)."""
        s = self._solver(timeout)
        s.add(self.args_equal(args))
        if error is not None:
            conds = [c for k, l, c, _ in self.az.errors if (k, l) == error]
            if not conds:
                return False
            s.add(z3.Or(*conds))
        else:
            if not self.returns:
                return False
            s.add(z3.Or(*[z3.And(pc, (v.s if isinstance(v, LV) else v) == concrete(result)) for pc, v in self.returns]))
        r = s.check()
        return True if r == z3.sat else (False if r == z3.unsat else None)

    def to_dict(self, confirm=True):
        d = {"function": self.fname, "signature": self.header(), "status": self.status}
        if self.status != "ok":
            d["reason"] = self.reason
            return d
        try:
            d["result"] = jsonable(self.result_info())
            d["relations"] = self.relations()
            d["errors"] = jsonable(self.possible_errors(confirm=confirm))
        except Budget as e:
            d = {"function": self.fname, "signature": self.header(), "status": "budget", "reason": str(e)}
        return d

    def header(self):
        ps = ", ".join(f"{pn}: {veri.tstr(pt)}" for pn, pt in self.f.params)
        return f"{self.fname}({ps}) -> {veri.tstr(self.f.ret)}"


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float) and x == INF:
        return "+inf"
    if isinstance(x, float) and x == -INF:
        return "-inf"
    return x


def fmt_interval(lo, hi):
    if lo == "+inf":
        return "(no value)"
    a = "(-inf" if lo in (None, "-inf") else f"[{lo}"
    b = "+inf)" if hi in (None, "+inf") else f"{hi}]"
    return f"{a}, {b}"


def text_summary(d) -> str:
    lines = [d["signature"]]
    if d["status"] != "ok":
        lines.append(f"  not analysed: {d.get('reason') or d['status']}")
        return "\n".join(lines)
    r = d["result"]
    if r.get("reachable") is False:
        lines.append("  never returns normally")
    elif r["type"] == "int":
        lines.append(f"  result: int in {fmt_interval(*r['range'])}")
    elif r["type"] == "bool":
        vals = r["values"]
        lines.append("  result: " + ("always True" if vals == [True] else "always False" if vals == [False]
                                     else "True or False"))
    else:
        el = "no elements" if r["elements"][0] == "+inf" else f"elements in {fmt_interval(*r['elements'])}"
        lines.append(f"  result: list[int], length in {fmt_interval(*r['len'])}, {el}")
    if d.get("relations"):
        lines.append("  always: " + "; ".join(d["relations"]))
    if not d.get("errors"):
        lines.append("  run-time errors: none possible")
    for e in d.get("errors", []):
        cond = f" when {e['condition']}" if e.get("condition") else ""
        ex = ""
        if e.get("example") is not None:
            ex = ", e.g. " + ", ".join(f"{k}={json.dumps(v)}" for k, v in e["example"].items())
        lines.append(f"  possible {e['kind']} at line {e['line']} ({e['message']}){cond}{ex}")
    return "\n".join(lines)


# --- readable conditions -------------------------------------------------------------

def cond_text(cond, max_len=100):
    """Python-like text of a condition that mentions only parameters; None otherwise."""
    try:
        t = zfmt(z3.simplify(cond))
    except (Unsupported, z3.Z3Exception, RecursionError):
        return None
    return t if len(t) <= max_len else None


BIN_OPS = {z3.Z3_OP_ADD: "+", z3.Z3_OP_SUB: "-", z3.Z3_OP_MUL: "*", z3.Z3_OP_LE: "<=", z3.Z3_OP_GE: ">=",
           z3.Z3_OP_LT: "<", z3.Z3_OP_GT: ">", z3.Z3_OP_EQ: "==", z3.Z3_OP_IDIV: "//", z3.Z3_OP_MOD: "%"}


def zfmt(e, top=True):
    if z3.is_true(e):
        return "True"
    if z3.is_false(e):
        return "False"
    if z3.is_int_value(e):
        return str(e.as_long())
    if z3.is_quantifier(e):
        raise Unsupported("quantifier")
    if z3.is_const(e):
        n = e.decl().name()
        if n.startswith("_"):
            raise Unsupported("internal symbol")
        return n
    k = e.decl().kind()
    a = [zfmt(x, False) for x in e.children()]
    if k in BIN_OPS:
        s = f" {BIN_OPS[k]} ".join(a)
        return s if top else f"({s})"
    if k == z3.Z3_OP_AND:
        return " and ".join(a) if top else "(" + " and ".join(a) + ")"
    if k == z3.Z3_OP_OR:
        return " or ".join(a) if top else "(" + " or ".join(a) + ")"
    if k == z3.Z3_OP_NOT:
        return f"not {a[0]}"
    if k == z3.Z3_OP_UMINUS:
        return f"-{a[0]}"
    if k == z3.Z3_OP_SEQ_LENGTH:
        return f"len({a[0]})"
    if k == z3.Z3_OP_SEQ_NTH:
        return f"{a[0]}[{a[1]}]"
    raise Unsupported(str(k))


# ---------------------------------------------------------------------------
# Concrete runs (confirm counter-examples; soundness test)
# ---------------------------------------------------------------------------

def run_outcome(prog, fname, args, fuel=100_000):
    try:
        v = veri.call(prog, fname, veri.copyv(args), fuel=fuel)
        return {"kind": None, "result": v}
    except VeriError as e:
        if e.kind == "runtime_error" and ("overflow" in e.message or "too large" in e.message):
            return {"kind": "unmodelled", "line": e.line, "message": e.message}
        return {"kind": e.kind, "line": e.line, "message": e.message}
    except RecursionError:
        return {"kind": "recursion_limit"}


def run_kind(prog, fname, args):
    o = run_outcome(prog, fname, args)
    return o["kind"], o.get("line")


def body_only(prog, fname, keep_requires=True):
    """Copy of prog whose function fname keeps only its requires (the summary describes the body)."""
    p2 = copy.deepcopy(prog)
    p2.funcs[fname].contracts = [c for c in p2.funcs[fname].contracts if keep_requires and c.kind == "requires"]
    return p2


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def summarize_program(prog, time_limit=30.0) -> list[dict]:
    out = []
    for name in prog.funcs:
        sm = Summary(prog, name, time_limit=time_limit)
        d = sm.to_dict()
        ens = [c for c in prog.funcs[name].contracts if c.kind == "ensures"]
        if ens and sm.status == "ok":
            d["contract_check"] = jsonable(sm.check_ensures(ens, run_prog=prog))
        out.append(d)
    return out


def main(argv) -> int:
    if not argv:
        print("usage: python veri.py summarize file.veri [--json out.json]")
        return 2
    res = veri.analyze(open(argv[0]).read())
    if not res["ok"]:
        print(json.dumps({"ok": False, "errors": res["errors"]}, indent=2))
        return 1
    summaries = summarize_program(res["program"])
    if "--json" in argv:
        with open(argv[argv.index("--json") + 1], "w") as fh:
            json.dump(summaries, fh, indent=1)
    for d in summaries:
        print(text_summary(d))
        cc = d.get("contract_check")
        if cc:
            ce = cc.get("counterexample")
            print(f"  ensures: {cc['verdict']}" + (f" (fails on {ce['args']}: {ce['outcome'].get('kind')})" if ce else ""))
    return 0
