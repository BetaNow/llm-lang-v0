"""Incremental prefix checker for Veri (v3 step 2: compiler-constrained decoding).

    viable(code, level)            can this prefix of a code block still be completed into a valid program?
    complete_ok(code, level, task) is this a finished program that passes the checks of `level`?

Levels:
  syntax  a completion exists that veri.parse accepts;
  scope   + no use of an undeclared variable, no re-declaration, no reserved name declared, known functions
          called with the right number of arguments (unknown functions are allowed until the end: they may
          be defined later); at the end, every called function exists and the task's function is defined;
  types   + every error of the static checker except `missing_return` (only final at the end); at the end the
          program must compile exactly as grade_veri compiles it (task signature, specification contracts).

The hard requirement is soundness: a prefix is rejected only if NO continuation can make it valid. Whenever the
checker cannot be sure, it accepts. test_prefix.py checks this on every character prefix of every reference
solution and of every compiling saved sample.

How it works. The prefix is tokenised like veri.tokenize, except that (1) the last line has no NEWLINE and no
closing DEDENTs, (2) a last line made of spaces is ignored (its indentation is not known yet), and (3) a token
touching the end of the text may still grow ("ret" -> "return", "<" -> "<=", "/" -> "//"): every form it can
take is tried. The token list ends with an END token, and veri's own recursive-descent parser runs on it; the
first time the parser looks at END, the prefix is viable (Incomplete). A parse error before that point is final.
For scope and types, the complete statements are closed (a bodiless block header gets `pass`) and run through
veri's checker; errors that later code could still fix (unknown functions, missing return) are ignored. Names
of the unfinished current statement are checked against the variables in scope at that point, which a probe
statement inserted at the statement's position reads from the checker.
"""
from __future__ import annotations

import dataclasses
import re
from collections import OrderedDict

import veri
from veri import Tok, VeriError

LEVELS = ("syntax", "scope", "types")
BUILTIN_ARITY = {"len": (1, 1), "abs": (1, 1), "min": (1, None), "max": (1, None), "sum": (1, 1),
                 "sorted": (1, 1), "reversed": (1, 1), "range": (1, 3), "all": (1, 1), "any": (1, 1)}
_GROW = {"-": ("-", "->", "-="), "=": ("=", "=="), "<": ("<", "<="), ">": (">", ">="), "+": ("+", "+="),
         "*": ("*", "*=")}
PROBE = "zz__probe"
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")


class Incomplete(Exception):
    """The parser reached the end of the prefix: it is viable."""


# ---------------------------------------------------------------------------
# Prefix tokenizer
# ---------------------------------------------------------------------------


def _name_forms(w, line):
    kind = "KW" if w in veri.KEYWORDS else "NAME"
    forms = [Tok(kind, w, line)]
    forms += [Tok("KW", k, line) for k in sorted(veri.KEYWORDS) if k != w and k.startswith(w)]
    if kind == "KW":
        forms.append(Tok("NAME", w + "_", line))  # e.g. "in" -> "index"
    # the parser reads the value of a NAME in types and in `.append`: "i" may become "int"
    forms += [Tok("NAME", v, line) for v in ("int", "bool", "list", "append") if v != w and v.startswith(w)]
    return forms


def prefix_tokenize(code: str):
    """(tokens, forms): tokens of the finished part; forms = the possible final forms of an unfinished last
    token ([] if there is none). Raises VeriError for a lexical error that no continuation can repair."""
    toks: list[Tok] = []
    forms: list[Tok] = []
    indents = [0]
    depth = 0
    lines = code.replace("\t", "    ").split("\n")
    n = len(lines)
    for lineno, raw in enumerate(lines, start=1):
        last = lineno == n
        stripped = raw.strip()
        if depth == 0:
            if not stripped or stripped.startswith("#"):
                continue
            col = len(raw) - len(raw.lstrip(" "))
            if col > indents[-1]:
                indents.append(col)
                toks.append(Tok("INDENT", "", lineno))
            else:
                while col < indents[-1]:
                    indents.pop()
                    toks.append(Tok("DEDENT", "", lineno))
                if col != indents[-1]:
                    raise VeriError("parse_error", lineno, "inconsistent indentation")
        i = len(raw) - len(raw.lstrip(" ")) if depth == 0 else 0
        L = len(raw)
        while i < L:
            c = raw[i]
            if c == " ":
                i += 1
                continue
            if c == "#":
                break
            if c.isdigit():
                j = i
                while j < L and raw[j].isdigit():
                    j += 1
                toks.append(Tok("INT", raw[i:j], lineno))
                i = j
                continue
            if c.isalpha() or c == "_":
                j = i
                while j < L and (raw[j].isalnum() or raw[j] == "_"):
                    j += 1
                w = raw[i:j]
                if last and j == L:
                    forms = _name_forms(w, lineno)
                else:
                    toks.append(Tok("KW" if w in veri.KEYWORDS else "NAME", w, lineno))
                i = j
                continue
            for op in veri.OPERATORS:
                if raw.startswith(op, i):
                    if last and i + len(op) == L and op in _GROW:
                        forms = [Tok("OP", o, lineno) for o in _GROW[op]]
                    else:
                        if op in "([":
                            depth += 1
                        elif op in ")]":
                            depth = max(0, depth - 1)
                        toks.append(Tok("OP", op, lineno))
                    i += len(op)
                    break
            else:
                if last and i == L - 1 and c in "/!":
                    forms = [Tok("OP", "//" if c == "/" else "!=", lineno)]
                    i += 1
                    continue
                raise VeriError("parse_error", lineno, f"unexpected character {c!r}")
        if depth == 0 and stripped and not stripped.startswith("#") and not last:
            toks.append(Tok("NEWLINE", "", lineno))
    return toks, forms


class _Toks(list):
    def __getitem__(self, i):
        t = list.__getitem__(self, i)
        if t.kind == "END":
            raise Incomplete
        return t


class _PrefixParser(veri.Parser):
    def __init__(self, code, toks):  # noqa: super().__init__ would tokenize the whole text
        self.src_lines = code.replace("\t", "    ").split("\n")
        self.toks = _Toks(toks)
        self.i = 0
        self.loop_depth = 0


def _syntax(code):
    """(viable, toks, ok_forms): ok_forms = the forms of the unfinished last token that parse ([] if none)."""
    try:
        toks, forms = prefix_tokenize(code)
    except VeriError:
        return False, None, None
    end = Tok("END", "", 0)
    ok_forms = []
    for f in forms or [None]:
        seq = toks + ([f] if f is not None else []) + [end]
        try:
            _PrefixParser(code, seq).program()
        except Incomplete:
            pass
        except (VeriError, RecursionError):
            continue
        if f is None:
            return True, toks, []
        ok_forms.append(f)
    return bool(ok_forms), toks, ok_forms


# ---------------------------------------------------------------------------
# Scope and types
# ---------------------------------------------------------------------------


def _walk(node):
    if isinstance(node, list):
        for x in node:
            yield from _walk(x)
    elif dataclasses.is_dataclass(node):
        yield node
        for f in dataclasses.fields(node):
            yield from _walk(getattr(node, f.name))


def _arity_errors(prog):
    """Calls to builtins with a wrong number of arguments (a user function cannot take a builtin's name)."""
    for f in prog.funcs.values():
        for n in _walk([c.cond for c in f.contracts] + f.body):
            if isinstance(n, veri.Call) and n.func in BUILTIN_ARITY and n.func not in prog.funcs:
                lo, hi = BUILTIN_ARITY[n.func]
                if len(n.args) < lo or (hi is not None and len(n.args) > hi):
                    return True
    return False


def _final_error(e, level, at_end):
    """Can more code still repair this checker error? False = it is final for this level."""
    k, m = e.kind, e.message
    if not at_end:
        if k == "missing_return" or (k == "name_error" and m.startswith("unknown function")):
            return False
        if "is a variable, not a function" in m:  # a function of that name may be defined later
            return False
    if level == "types":
        return True
    if k == "name_error":
        return True
    return k == "type_error" and ("argument(s), got" in m or "must be called" in m or "is a variable, not a function" in m)


class _ProbeChecker(veri.Checker):
    seen = None

    def e_Call(self, e, s):
        if e.func == PROBE:
            self.seen = {k for sc in s for k in sc}
            return veri.BOOL
        return super().e_Call(e, s)


_cache: OrderedDict = OrderedDict()


def _cached(key, fn):
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    v = fn()
    _cache[key] = v
    if len(_cache) > 20_000:
        _cache.popitem(last=False)
    return v


def _closed_ok(text, level):
    """The complete statements (with `pass` under a bodiless header) contain no final error."""
    try:
        prog = veri.parse(text)
    except (VeriError, RecursionError):
        return True  # cannot close it this way: do not judge
    if any(_final_error(e, level, False) for e in veri.check(prog)):
        return False
    return not (level == "scope" and _arity_errors(prog))


def _visible(text):
    """Names in scope at the probe statement, or None if unknown."""
    try:
        prog = veri.parse(text)
    except (VeriError, RecursionError):
        return None
    c = _ProbeChecker(prog)
    try:
        c.run()
    except Exception:  # noqa: a probe that cannot be checked tells nothing
        return None
    return c.seen


def _indent(line):
    return len(line) - len(line.lstrip(" "))


def _names_ok(stmt, forms, visible, word=""):
    """Early check of the names of the unfinished current statement (finished tokens `stmt`, possible forms of
    an unfinished last token `forms`, raw text `word` of an unfinished last name).

    A statement that starts with a name is an assignment or `.append` to that name (veri's _simple_stmt has
    no other form), so the name must be a visible variable: checked even while the name is still growing."""
    partial = bool(forms)
    if not stmt:
        if word and forms and not any(f.kind == "KW" for f in forms):
            return any(v.startswith(word) for v in visible)
        return True
    if stmt[0].kind == "NAME" and stmt[0].value not in visible:
        return False
    is_ens = stmt[0].kind == "KW" and stmt[0].value == "ensures"
    depth = 0
    comp_vars, line_vars, pending = set(), set(), []
    n = len(stmt)
    for j, t in enumerate(stmt):
        if t.kind == "OP":
            if t.value in ("(", "["):
                depth += 1
            elif t.value in (")", "]"):
                depth = max(0, depth - 1)
            continue
        if t.kind != "NAME" or not (j + 1 < n or partial):
            continue  # the last name may still grow
        prev = stmt[j - 1] if j else None
        nxt = stmt[j + 1] if j + 1 < n else None
        if prev is not None and prev.kind == "KW" and prev.value in ("let", "for"):
            if t.value in veri.RESERVED or t.value in visible:
                return False  # reserved, or re-declared
            if prev.value == "for":
                (comp_vars if depth else line_vars).add(t.value)
            continue
        if t.value in ("int", "bool", "list"):
            continue  # type annotations
        if (nxt is not None and nxt.kind == "OP" and nxt.value == "(") or \
                (prev is not None and prev.kind == "OP" and prev.value == "."):
            continue  # a call (checked when the statement is complete) or `.append`
        if is_ens and t.value == "result":
            continue
        if depth:
            pending.append(t.value)  # may be a comprehension variable bound later in the brackets
        elif t.value not in visible and t.value not in line_vars:
            return False
    if depth == 0:
        for name in pending:
            if name not in visible and name not in comp_vars and name not in line_vars:
                return False
    return True


def _semantic(code, toks, forms, level):
    lines = code.replace("\t", "    ").split("\n")
    cut = max((k for k, t in enumerate(toks) if t.kind == "NEWLINE"), default=-1)
    complete = "\n".join(lines[: toks[cut].line]) + "\n" if cut >= 0 else ""
    if complete:
        prev_nl = max((k for k, t in enumerate(toks[:cut]) if t.kind == "NEWLINE"), default=-1)
        head = next(t for t in toks[prev_nl + 1: cut] if t.kind not in ("INDENT", "DEDENT"))
        closed = complete
        if toks[cut - 1].kind == "OP" and toks[cut - 1].value == ":":
            closed += " " * (_indent(lines[head.line - 1]) + 4) + "pass\n"
        if not _cached(("closed", level, closed), lambda: _closed_ok(closed, level)):
            return False
    stmt = [t for t in toks[cut + 1:] if t.kind not in ("INDENT", "DEDENT")]
    first = stmt[0] if stmt else (forms[0] if forms else None)
    if first is None or (first.kind == "KW" and first.value == "def"):
        return True
    col = _indent(lines[first.line - 1])
    if col == 0:
        return True
    probe = complete + " " * col + f"assert {PROBE}()\n"
    visible = _cached(("probe", probe), lambda: _visible(probe))
    if visible is None:
        return True
    m = _WORD.search(code)
    return _names_ok(stmt, forms, visible, m.group(0) if (m and forms) else "")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def viable(code: str, level: str = "syntax") -> bool:
    assert level in LEVELS, level
    ok, toks, ok_forms = _syntax(code)
    if not ok or level == "syntax":
        return ok
    return _semantic(code, toks, ok_forms, level)


def complete_ok(code: str, level: str, task=None) -> bool:
    """A finished program: veri.parse accepts it (syntax); no name or arity error and the task's function is
    defined (scope); it compiles as grade_veri compiles it (types)."""
    assert level in LEVELS, level
    try:
        prog = veri.parse(code)
    except (VeriError, RecursionError):
        return False
    if not prog.funcs:
        return False
    if level == "syntax":
        return True
    if level == "scope":
        if task is not None and task["name"] not in prog.funcs:
            return False
        errs = veri.check(prog)
        return not any(_final_error(e, "scope", True) for e in errs) and not _arity_errors(prog)
    import harness  # noqa: local import keeps this module free of the task files for syntax/scope
    if task is None:
        return not veri.check(prog)
    spec = harness.task_func(task)
    f = prog.funcs.get(task["name"])
    if f is None or f.params != spec.params or f.ret != spec.ret:
        return False
    have = {c.text for c in f.contracts}
    f.contracts = f.contracts + [c for c in spec.contracts if c.text not in have]
    return not veri.check(prog)
