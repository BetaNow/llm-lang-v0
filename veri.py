"""Veri: a small language designed so that code written by an LLM is verifiable.

Python-like syntax, but:
  * explicit types everywhere (int, bool, list[int]) and static type checking;
  * variables must be declared with `let` (block scope, no shadowing);
  * `requires` / `ensures` contracts checked at run time;
  * no truthiness, no negative indexes, no `/` division;
  * every error is a JSON object {kind, line, message}.

API:
    parse(src) -> Program                  (raises VeriError)
    check(program) -> list[VeriError]      (static checking)
    call(program, name, args) -> value     (raises VeriError)
    analyze(src) -> dict                   (parse + check, JSON result)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Structured errors
# ---------------------------------------------------------------------------

ERROR_KINDS = {
    "parse_error",        # invalid syntax
    "type_error",         # incompatible types (static)
    "name_error",         # unknown or redeclared variable / function (static)
    "missing_return",     # some path of the function returns nothing (static)
    "signature_mismatch", # the function does not match the requested signature
    "requires_violation", # precondition false at call time
    "ensures_violation",  # postcondition false at return
    "assert_violation",   # failed assert
    "index_error",        # index out of range (including negative)
    "zero_division",
    "timeout",            # execution budget exhausted
    "recursion_limit",
    "runtime_error",
}


class VeriError(Exception):
    def __init__(self, kind: str, line: int, message: str, **extra: Any):
        assert kind in ERROR_KINDS, kind
        super().__init__(message)
        self.kind, self.line, self.message, self.extra = kind, line, message, extra

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "line": self.line, "message": self.message}
        d.update(self.extra)
        return d

    def __str__(self) -> str:
        return json.dumps(self.to_dict())


# ---------------------------------------------------------------------------
# Lexer (with INDENT / DEDENT, like Python)
# ---------------------------------------------------------------------------

KEYWORDS = {
    "def", "let", "if", "elif", "else", "while", "for", "in", "return",
    "requires", "ensures", "assert", "and", "or", "not", "True", "False", "pass",
    "break", "continue",
}
OPERATORS = [
    "->", "//", "==", "!=", "<=", ">=", "+=", "-=", "*=",
    "+", "-", "*", "%", "<", ">", "=", "(", ")", "[", "]", ",", ":", ".",
]


@dataclass
class Tok:
    kind: str  # NAME KW INT OP NEWLINE INDENT DEDENT EOF
    value: str
    line: int


def tokenize(src: str) -> list[Tok]:
    toks: list[Tok] = []
    indents = [0]
    depth = 0  # bracket depth: newlines inside brackets are ignored
    lines = src.replace("\t", "    ").split("\n")
    for lineno, raw in enumerate(lines, start=1):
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
        while i < len(raw):
            c = raw[i]
            if c == " ":
                i += 1
                continue
            if c == "#":
                break
            if c.isdigit():
                j = i
                while j < len(raw) and raw[j].isdigit():
                    j += 1
                toks.append(Tok("INT", raw[i:j], lineno))
                i = j
                continue
            if c.isalpha() or c == "_":
                j = i
                while j < len(raw) and (raw[j].isalnum() or raw[j] == "_"):
                    j += 1
                w = raw[i:j]
                toks.append(Tok("KW" if w in KEYWORDS else "NAME", w, lineno))
                i = j
                continue
            for op in OPERATORS:
                if raw.startswith(op, i):
                    if op in "([":
                        depth += 1
                    elif op in ")]":
                        depth = max(0, depth - 1)
                    toks.append(Tok("OP", op, lineno))
                    i += len(op)
                    break
            else:
                if c == "/":
                    raise VeriError("parse_error", lineno, "'/' is not allowed: use '//' for integer division")
                if c in "'\"":
                    raise VeriError("parse_error", lineno, "strings are not supported in Veri")
                raise VeriError("parse_error", lineno, f"unexpected character {c!r}")
        if depth == 0 and stripped and not stripped.startswith("#"):
            toks.append(Tok("NEWLINE", "", lineno))
    last = len(lines)
    if depth != 0:
        raise VeriError("parse_error", last, "unclosed parenthesis or bracket")
    while len(indents) > 1:
        indents.pop()
        toks.append(Tok("DEDENT", "", last))
    toks.append(Tok("EOF", "", last))
    return toks


# ---------------------------------------------------------------------------
# AST
# ---------------------------------------------------------------------------

INT, BOOL = ("int",), ("bool",)


def ListT(elem):
    return ("list", elem)


ANYLIST = ("list", None)  # type of []


def tstr(t) -> str:
    if t is None:
        return "?"
    if t[0] == "list":
        return f"list[{tstr(t[1])}]"
    return t[0]


@dataclass
class Node:
    line: int


@dataclass
class Num(Node):
    value: int


@dataclass
class BoolLit(Node):
    value: bool


@dataclass
class Name(Node):
    id: str


@dataclass
class ListLit(Node):
    elts: list


@dataclass
class Comp(Node):  # [elt for var in it if cond]
    elt: Any
    var: str
    it: Any
    cond: Any


@dataclass
class BinOp(Node):
    op: str
    left: Any
    right: Any


@dataclass
class Unary(Node):
    op: str
    operand: Any


@dataclass
class BoolOp(Node):
    op: str  # and / or
    left: Any
    right: Any


@dataclass
class Compare(Node):
    first: Any
    ops: list
    rest: list


@dataclass
class Ternary(Node):
    cond: Any
    then: Any
    orelse: Any


@dataclass
class Call(Node):
    func: str
    args: list


@dataclass
class Index(Node):
    target: Any
    index: Any


@dataclass
class Slice(Node):
    target: Any
    lo: Any
    hi: Any


@dataclass
class Let(Node):
    name: str
    type: tuple
    value: Any


@dataclass
class Assign(Node):
    name: str
    index: Any  # None or an index expression
    value: Any


@dataclass
class Append(Node):
    name: str
    value: Any


@dataclass
class If(Node):
    branches: list  # [(cond, body)]
    orelse: list


@dataclass
class While(Node):
    cond: Any
    body: list


@dataclass
class For(Node):
    var: str
    it: Any
    body: list


@dataclass
class Return(Node):
    value: Any


@dataclass
class Assert(Node):
    cond: Any


@dataclass
class Pass(Node):
    pass


@dataclass
class Break(Node):
    pass


@dataclass
class Continue(Node):
    pass


@dataclass
class Contract(Node):
    kind: str  # requires / ensures
    cond: Any
    text: str = ""


@dataclass
class FuncDef(Node):
    name: str
    params: list  # [(name, type)]
    ret: tuple
    contracts: list
    body: list


@dataclass
class Program:
    funcs: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class Parser:
    def __init__(self, src: str):
        self.src_lines = src.replace("\t", "    ").split("\n")
        self.toks = tokenize(src)
        self.i = 0
        self.loop_depth = 0

    # helpers
    @property
    def tok(self) -> Tok:
        return self.toks[self.i]

    def at(self, kind: str, value: str | None = None) -> bool:
        t = self.tok
        return t.kind == kind and (value is None or t.value == value)

    def at_op(self, *vals) -> bool:
        return self.tok.kind == "OP" and self.tok.value in vals

    def at_kw(self, *vals) -> bool:
        return self.tok.kind == "KW" and self.tok.value in vals

    def next(self) -> Tok:
        t = self.tok
        self.i += 1
        return t

    def expect(self, kind: str, value: str | None = None, what: str = "") -> Tok:
        if not self.at(kind, value):
            t = self.tok
            got = t.value or t.kind
            exp = value or kind
            raise VeriError("parse_error", t.line, f"expected {what or repr(exp)}, got {got!r}")
        return self.next()

    # program
    def program(self) -> Program:
        prog = Program()
        while not self.at("EOF"):
            if self.at("NEWLINE"):
                self.next()
                continue
            if not self.at_kw("def"):
                t = self.tok
                raise VeriError("parse_error", t.line, "only function definitions ('def') are allowed at top level")
            f = self.funcdef()
            if f.name in prog.funcs:
                raise VeriError("name_error", f.line, f"function '{f.name}' is defined twice")
            prog.funcs[f.name] = f
        return prog

    def type_(self):
        t = self.expect("NAME", what="a type (int, bool, list[int])")
        if t.value == "int":
            return INT
        if t.value == "bool":
            return BOOL
        if t.value == "list":
            self.expect("OP", "[")
            inner = self.type_()
            self.expect("OP", "]")
            return ListT(inner)
        raise VeriError("parse_error", t.line, f"unknown type '{t.value}' (allowed: int, bool, list[int])")

    def funcdef(self) -> FuncDef:
        line = self.expect("KW", "def").line
        name = self.expect("NAME", what="function name").value
        self.expect("OP", "(")
        params = []
        while not self.at_op(")"):
            p = self.expect("NAME", what="parameter name")
            if not self.at_op(":"):
                raise VeriError("parse_error", p.line, f"parameter '{p.value}' needs a type annotation, e.g. '{p.value}: int'")
            self.next()
            params.append((p.value, self.type_()))
            if not self.at_op(")"):
                self.expect("OP", ",")
        self.expect("OP", ")")
        if not self.at_op("->"):
            raise VeriError("parse_error", self.tok.line, f"function '{name}' needs a return type, e.g. '-> int'")
        self.next()
        ret = self.type_()
        self.expect("OP", ":")
        self.expect("NEWLINE")
        self.expect("INDENT", what="an indented function body")
        contracts = []
        while self.at_kw("requires", "ensures"):
            t = self.next()
            cond = self.expr()
            text = self.src_lines[t.line - 1].strip()
            self.expect("NEWLINE")
            contracts.append(Contract(t.line, t.value, cond, text))
        body = []
        while not self.at("DEDENT"):
            body.append(self.stmt())
        self.next()
        return FuncDef(line, name, params, ret, contracts, body)

    def block(self) -> list:
        self.expect("OP", ":")
        if not self.at("NEWLINE"):  # single-line block: `if c: return x`
            return [self.simple_stmt()]
        self.next()
        self.expect("INDENT", what="an indented block")
        body = []
        while not self.at("DEDENT"):
            body.append(self.stmt())
        self.next()
        return body

    def loop_block(self) -> list:
        self.loop_depth += 1
        try:
            return self.block()
        finally:
            self.loop_depth -= 1

    def stmt(self):
        t = self.tok
        if self.at_kw("if"):
            self.next()
            branches = [(self.expr(), self.block())]
            orelse = []
            while self.at_kw("elif"):
                self.next()
                branches.append((self.expr(), self.block()))
            if self.at_kw("else"):
                self.next()
                orelse = self.block()
            return If(t.line, branches, orelse)
        if self.at_kw("while"):
            self.next()
            cond = self.expr()
            return While(t.line, cond, self.loop_block())
        if self.at_kw("for"):
            self.next()
            var = self.expect("NAME", what="loop variable").value
            self.expect("KW", "in")
            it = self.expr()
            return For(t.line, var, it, self.loop_block())
        if self.at_kw("requires", "ensures"):
            raise VeriError("parse_error", t.line, f"'{t.value}' must appear at the start of the function body, before any statement")
        if self.at_kw("def"):
            raise VeriError("parse_error", t.line, "nested functions are not allowed")
        return self.simple_stmt()

    def simple_stmt(self):
        s = self._simple_stmt()
        if not self.at("NEWLINE"):
            raise VeriError("parse_error", self.tok.line, f"unexpected {self.tok.value or self.tok.kind!r} at end of statement")
        self.next()
        return s

    def _simple_stmt(self):
        t = self.tok
        if self.at_kw("let"):
            self.next()
            name = self.expect("NAME", what="variable name")
            if not self.at_op(":"):
                raise VeriError("parse_error", name.line, f"'let {name.value}' needs a type, e.g. 'let {name.value}: int = 0'")
            self.next()
            ty = self.type_()
            self.expect("OP", "=")
            return Let(t.line, name.value, ty, self.expr())
        if self.at_kw("return"):
            self.next()
            if self.at("NEWLINE"):
                raise VeriError("parse_error", t.line, "'return' needs a value")
            return Return(t.line, self.expr())
        if self.at_kw("assert"):
            self.next()
            return Assert(t.line, self.expr())
        if self.at_kw("pass"):
            self.next()
            return Pass(t.line)
        if self.at_kw("break", "continue"):
            self.next()
            if self.loop_depth == 0:
                raise VeriError("parse_error", t.line, f"'{t.value}' outside of a loop")
            return Break(t.line) if t.value == "break" else Continue(t.line)
        # assignment, x[i] = e, x += e, xs.append(e)
        if self.at("NAME"):
            name = self.next().value
            if self.at_op("."):
                self.next()
                meth = self.expect("NAME", what="method name").value
                if meth != "append":
                    raise VeriError("parse_error", t.line, f"unknown method '.{meth}' (only 'xs.append(v)' is supported)")
                self.expect("OP", "(")
                v = self.expr()
                self.expect("OP", ")")
                return Append(t.line, name, v)
            index = None
            if self.at_op("["):
                self.next()
                index = self.expr()
                self.expect("OP", "]")
            if self.at_op("="):
                self.next()
                return Assign(t.line, name, index, self.expr())
            if self.at_op("+=", "-=", "*="):
                op = self.next().value[0]
                target = Name(t.line, name) if index is None else Index(t.line, Name(t.line, name), index)
                return Assign(t.line, name, index, BinOp(t.line, op, target, self.expr()))
            if self.at_op(":") and index is None:
                raise VeriError("parse_error", t.line, f"variable declarations need 'let': 'let {name}: <type> = ...'")
            if self.at_op(","):
                raise VeriError("parse_error", t.line, "tuple assignment is not supported in Veri (assign one variable per line)")
        raise VeriError("parse_error", t.line, "expected a statement (let, assignment, if, while, for, return, assert, xs.append(v))")

    # expressions (Python precedence)
    def expr(self):
        e = self.or_expr()
        if self.at_kw("if"):
            line = self.next().line
            cond = self.or_expr()
            self.expect("KW", "else", what="'else' in conditional expression")
            return Ternary(line, cond, e, self.expr())
        return e

    def or_expr(self):
        e = self.and_expr()
        while self.at_kw("or"):
            line = self.next().line
            e = BoolOp(line, "or", e, self.and_expr())
        return e

    def and_expr(self):
        e = self.not_expr()
        while self.at_kw("and"):
            line = self.next().line
            e = BoolOp(line, "and", e, self.not_expr())
        return e

    def not_expr(self):
        if self.at_kw("not"):
            line = self.next().line
            return Unary(line, "not", self.not_expr())
        return self.comparison()

    def comparison(self):
        first = self.arith()
        ops, rest = [], []
        while True:
            if self.at_op("==", "!=", "<", "<=", ">", ">="):
                ops.append(self.next().value)
            elif self.at_kw("in"):
                self.next()
                ops.append("in")
            elif self.at_kw("not") and self.toks[self.i + 1].kind == "KW" and self.toks[self.i + 1].value == "in":
                self.next()
                self.next()
                ops.append("not in")
            else:
                break
            rest.append(self.arith())
        return Compare(first.line, first, ops, rest) if ops else first

    def arith(self):
        e = self.term()
        while self.at_op("+", "-"):
            t = self.next()
            e = BinOp(t.line, t.value, e, self.term())
        return e

    def term(self):
        e = self.unary()
        while self.at_op("*", "//", "%"):
            t = self.next()
            e = BinOp(t.line, t.value, e, self.unary())
        return e

    def unary(self):
        if self.at_op("-"):
            line = self.next().line
            return Unary(line, "-", self.unary())
        return self.postfix()

    def postfix(self):
        e = self.atom()
        while True:
            if self.at_op("["):
                line = self.next().line
                lo = None if self.at_op(":") else self.expr()
                if self.at_op(":"):
                    self.next()
                    hi = None if self.at_op("]") else self.expr()
                    self.expect("OP", "]")
                    e = Slice(line, e, lo, hi)
                else:
                    self.expect("OP", "]")
                    e = Index(line, e, lo)
            elif self.at_op("."):
                raise VeriError("parse_error", self.tok.line, "method calls are not allowed in expressions (only 'xs.append(v)' as a statement)")
            else:
                return e

    def atom(self):
        t = self.tok
        if t.kind == "INT":
            self.next()
            return Num(t.line, int(t.value))
        if self.at_kw("True", "False"):
            self.next()
            return BoolLit(t.line, t.value == "True")
        if t.kind == "NAME":
            self.next()
            if self.at_op("("):
                self.next()
                args = []
                while not self.at_op(")"):
                    a = self.expr()
                    if self.at_kw("for"):  # all(x > 0 for x in xs)
                        a = self.comp_tail(a)
                    args.append(a)
                    if not self.at_op(")"):
                        self.expect("OP", ",")
                self.expect("OP", ")")
                return Call(t.line, t.value, args)
            return Name(t.line, t.value)
        if self.at_op("("):
            self.next()
            e = self.expr()
            if self.at_op(","):
                raise VeriError("parse_error", t.line, "tuples are not supported in Veri")
            self.expect("OP", ")")
            return e
        if self.at_op("["):
            self.next()
            if self.at_op("]"):
                self.next()
                return ListLit(t.line, [])
            first = self.expr()
            if self.at_kw("for"):
                c = self.comp_tail(first)
                self.expect("OP", "]")
                return c
            elts = [first]
            while self.at_op(","):
                self.next()
                if self.at_op("]"):
                    break
                elts.append(self.expr())
            self.expect("OP", "]")
            return ListLit(t.line, elts)
        raise VeriError("parse_error", t.line, f"unexpected {t.value or t.kind!r} in expression")

    def comp_tail(self, elt):
        line = self.expect("KW", "for").line
        var = self.expect("NAME", what="comprehension variable").value
        self.expect("KW", "in")
        it = self.or_expr()
        cond = None
        if self.at_kw("if"):
            self.next()
            cond = self.or_expr()
        return Comp(line, elt, var, it, cond)


def parse(src: str) -> Program:
    return Parser(src).program()


# ---------------------------------------------------------------------------
# Static checker (types, names, return paths)
# ---------------------------------------------------------------------------

BUILTINS = {"len", "abs", "min", "max", "sum", "sorted", "reversed", "range", "all", "any"}
RESERVED = BUILTINS | {"int", "bool", "list"}  # `result` stays usable in the body


def compatible(expected, got) -> bool:
    if expected == got:
        return True
    if expected and got and expected[0] == "list" and got[0] == "list":
        return expected[1] is None or got[1] is None or compatible(expected[1], got[1])
    return False


class Checker:
    def __init__(self, prog: Program):
        self.prog = prog
        self.errors: list[VeriError] = []

    def err(self, kind, line, msg):
        self.errors.append(VeriError(kind, line, msg))

    def run(self) -> list[VeriError]:
        for f in self.prog.funcs.values():
            self.func(f)
        return self.errors

    def func(self, f: FuncDef):
        self.cur = f
        scope: dict = {}
        for name, ty in f.params:
            if name in RESERVED or name == "result":
                self.err("name_error", f.line, f"'{name}' is a reserved name")
            if name in scope:
                self.err("name_error", f.line, f"duplicate parameter '{name}'")
            scope[name] = ty
        scopes = [scope]
        for c in f.contracts:
            s = scopes + ([{"result": f.ret}] if c.kind == "ensures" else [])
            t = self.expr(c.cond, s)
            if t is not None and t != BOOL:
                self.err("type_error", c.line, f"'{c.kind}' condition must be bool, got {tstr(t)}")
        self.block(f.body, scopes + [{}])
        if not self.returns(f.body):
            self.err("missing_return", f.line, f"function '{f.name}' may finish without returning a value of type {tstr(f.ret)}")

    def returns(self, body) -> bool:
        if not body:
            return False
        last = body[-1]
        if isinstance(last, Return):
            return True
        if isinstance(last, If):
            return bool(last.orelse) and all(self.returns(b) for _, b in last.branches) and self.returns(last.orelse)
        if isinstance(last, While) and isinstance(last.cond, BoolLit) and last.cond.value:
            return True
        return False

    def lookup(self, name, scopes):
        for s in reversed(scopes):
            if name in s:
                return s[name]
        return None

    def declare(self, name, ty, scopes, line):
        if name in RESERVED:
            self.err("name_error", line, f"'{name}' is a reserved name")
        elif self.lookup(name, scopes) is not None:
            self.err("name_error", line, f"variable '{name}' is already declared (use '{name} = ...' to reassign)")
        scopes[-1][name] = ty

    def block(self, body, scopes):
        for s in body:
            self.stmt(s, scopes)

    def stmt(self, s, scopes):
        if isinstance(s, Let):
            t = self.expr(s.value, scopes)
            if t is not None and not compatible(s.type, t):
                self.err("type_error", s.line, f"cannot initialise '{s.name}: {tstr(s.type)}' with a value of type {tstr(t)}")
            self.declare(s.name, s.type, scopes, s.line)
        elif isinstance(s, Assign):
            vt = self.lookup(s.name, scopes)
            if vt is None:
                self.err("name_error", s.line, f"assignment to undeclared variable '{s.name}' (declare it first with 'let {s.name}: <type> = ...')")
                self.expr(s.value, scopes)
                return
            target = vt
            if s.index is not None:
                if vt[0] != "list":
                    self.err("type_error", s.line, f"'{s.name}' has type {tstr(vt)} and cannot be indexed")
                    return
                it = self.expr(s.index, scopes)
                if it is not None and it != INT:
                    self.err("type_error", s.line, f"list index must be int, got {tstr(it)}")
                target = vt[1]
            t = self.expr(s.value, scopes)
            if t is not None and not compatible(target, t):
                self.err("type_error", s.line, f"cannot assign a value of type {tstr(t)} to '{s.name}' of type {tstr(target)}")
        elif isinstance(s, Append):
            vt = self.lookup(s.name, scopes)
            t = self.expr(s.value, scopes)
            if vt is None:
                self.err("name_error", s.line, f"undeclared variable '{s.name}'")
            elif vt[0] != "list":
                self.err("type_error", s.line, f"'.append' needs a list, '{s.name}' has type {tstr(vt)}")
            elif t is not None and vt[1] is not None and not compatible(vt[1], t):
                self.err("type_error", s.line, f"cannot append {tstr(t)} to {tstr(vt)}")
        elif isinstance(s, If):
            for cond, body in s.branches:
                self.cond(cond, scopes, "if")
                self.block(body, scopes + [{}])
            self.block(s.orelse, scopes + [{}])
        elif isinstance(s, While):
            self.cond(s.cond, scopes, "while")
            self.block(s.body, scopes + [{}])
        elif isinstance(s, For):
            t = self.expr(s.it, scopes)
            if t is not None and t[0] != "list":
                self.err("type_error", s.line, f"'for' needs a list to iterate over, got {tstr(t)}")
                t = ANYLIST
            inner = [{}]
            self.declare(s.var, (t[1] if t else None) or INT, scopes + inner, s.line)
            self.block(s.body, scopes + inner)
        elif isinstance(s, Return):
            t = self.expr(s.value, scopes)
            if t is not None and not compatible(self.cur.ret, t):
                self.err("type_error", s.line, f"function '{self.cur.name}' must return {tstr(self.cur.ret)}, got {tstr(t)}")
        elif isinstance(s, Assert):
            self.cond(s.cond, scopes, "assert")

    def cond(self, e, scopes, what):
        t = self.expr(e, scopes)
        if t is not None and t != BOOL:
            self.err("type_error", e.line, f"'{what}' condition must be bool, got {tstr(t)} (no implicit truthiness in Veri)")

    def expr(self, e, scopes):
        """Return the type, or None if an error was already reported."""
        m = getattr(self, "e_" + type(e).__name__)
        return m(e, scopes)

    def e_Num(self, e, s):
        return INT

    def e_BoolLit(self, e, s):
        return BOOL

    def e_Name(self, e, s):
        t = self.lookup(e.id, s)
        if t is None:
            if e.id in self.prog.funcs or e.id in BUILTINS:
                self.err("type_error", e.line, f"'{e.id}' is a function and must be called")
            else:
                self.err("name_error", e.line, f"undeclared variable '{e.id}'")
        return t

    def e_ListLit(self, e, s):
        if not e.elts:
            return ANYLIST
        ts = [self.expr(x, s) for x in e.elts]
        if any(t is None for t in ts):
            return None
        for t in ts[1:]:
            if not compatible(ts[0], t):
                self.err("type_error", e.line, f"list elements must all have the same type ({tstr(ts[0])} vs {tstr(t)})")
                return None
        return ListT(ts[0])

    def e_Comp(self, e, s):
        it = self.expr(e.it, s)
        if it is not None and it[0] != "list":
            self.err("type_error", e.line, f"comprehension needs a list to iterate over, got {tstr(it)}")
            return None
        inner = s + [{}]
        self.declare(e.var, (it[1] if it else None) or INT, inner, e.line)
        if e.cond is not None:
            self.cond(e.cond, inner, "comprehension if")
        t = self.expr(e.elt, inner)
        return ListT(t) if t is not None else None

    def e_BinOp(self, e, s):
        a, b = self.expr(e.left, s), self.expr(e.right, s)
        if a is None or b is None:
            return None
        if e.op == "+" and a[0] == "list" and b[0] == "list":
            if not compatible(a, b):
                self.err("type_error", e.line, f"cannot concatenate {tstr(a)} and {tstr(b)}")
                return None
            return a if a[1] is not None else b
        if a != INT or b != INT:
            self.err("type_error", e.line, f"operator '{e.op}' needs int operands, got {tstr(a)} and {tstr(b)}")
            return None
        return INT

    def e_Unary(self, e, s):
        t = self.expr(e.operand, s)
        if t is None:
            return None
        want = BOOL if e.op == "not" else INT
        if t != want:
            self.err("type_error", e.line, f"operator '{e.op}' needs {tstr(want)}, got {tstr(t)}")
            return None
        return want

    def e_BoolOp(self, e, s):
        a, b = self.expr(e.left, s), self.expr(e.right, s)
        for t in (a, b):
            if t is not None and t != BOOL:
                self.err("type_error", e.line, f"'{e.op}' needs bool operands, got {tstr(t)}")
                return None
        return BOOL if a and b else None

    def e_Compare(self, e, s):
        ts = [self.expr(x, s) for x in [e.first] + e.rest]
        if any(t is None for t in ts):
            return None
        for op, a, b in zip(e.ops, ts, ts[1:]):
            if op in ("<", "<=", ">", ">="):
                if a != INT or b != INT:
                    self.err("type_error", e.line, f"'{op}' needs int operands, got {tstr(a)} and {tstr(b)}")
                    return None
            elif op in ("==", "!="):
                if not compatible(a, b):
                    self.err("type_error", e.line, f"cannot compare {tstr(a)} with {tstr(b)}")
                    return None
            else:  # in / not in
                if b[0] != "list" or (b[1] is not None and not compatible(b[1], a)):
                    self.err("type_error", e.line, f"'{op}' needs an element and a list, got {tstr(a)} and {tstr(b)}")
                    return None
        return BOOL

    def e_Ternary(self, e, s):
        self.cond(e.cond, s, "conditional expression")
        a, b = self.expr(e.then, s), self.expr(e.orelse, s)
        if a is None or b is None:
            return None
        if not compatible(a, b):
            self.err("type_error", e.line, f"both branches of a conditional expression must have the same type ({tstr(a)} vs {tstr(b)})")
            return None
        return a if a != ANYLIST else b

    def e_Index(self, e, s):
        t, i = self.expr(e.target, s), self.expr(e.index, s)
        if t is None or i is None:
            return None
        if t[0] != "list":
            self.err("type_error", e.line, f"cannot index a value of type {tstr(t)}")
            return None
        if i != INT:
            self.err("type_error", e.line, f"list index must be int, got {tstr(i)}")
            return None
        return t[1]

    def e_Slice(self, e, s):
        t = self.expr(e.target, s)
        for b in (e.lo, e.hi):
            if b is not None:
                bt = self.expr(b, s)
                if bt is not None and bt != INT:
                    self.err("type_error", e.line, f"slice bounds must be int, got {tstr(bt)}")
        if t is not None and t[0] != "list":
            self.err("type_error", e.line, f"cannot slice a value of type {tstr(t)}")
            return None
        return t

    def e_Call(self, e, s):
        ts = [self.expr(a, s) for a in e.args]
        if any(t is None for t in ts):
            return None
        n = len(ts)
        name = e.func

        def bad(msg):
            self.err("type_error", e.line, f"{name}(): {msg}")
            return None

        if name in self.prog.funcs:
            f = self.prog.funcs[name]
            if n != len(f.params):
                return bad(f"expected {len(f.params)} argument(s), got {n}")
            for (pn, pt), t in zip(f.params, ts):
                if not compatible(pt, t):
                    return bad(f"argument '{pn}' must be {tstr(pt)}, got {tstr(t)}")
            return f.ret
        if name not in BUILTINS:
            if self.lookup(name, s) is not None:
                return bad("is a variable, not a function")
            self.err("name_error", e.line, f"unknown function '{name}'")
            return None
        is_list = [t[0] == "list" for t in ts]
        if name == "len":
            if n != 1 or not is_list[0]:
                return bad("expects one list")
            return INT
        if name == "abs":
            if ts != [INT]:
                return bad("expects one int")
            return INT
        if name in ("min", "max"):
            if n == 1 and compatible(ListT(INT), ts[0]):
                return INT
            if n >= 2 and all(t == INT for t in ts):
                return INT
            return bad("expects a list[int] or several ints")
        if name == "sum":
            if n != 1 or not compatible(ListT(INT), ts[0]):
                return bad("expects one list[int]")
            return INT
        if name == "sorted":
            if n != 1 or not compatible(ListT(INT), ts[0]):
                return bad("expects one list[int]")
            return ListT(INT)
        if name == "reversed":
            if n != 1 or not is_list[0]:
                return bad("expects one list")
            return ts[0]
        if name == "range":
            if not 1 <= n <= 3 or any(t != INT for t in ts):
                return bad("expects 1 to 3 int arguments")
            return ListT(INT)
        if name in ("all", "any"):
            if n != 1 or not compatible(ListT(BOOL), ts[0]):
                return bad("expects a list[bool] (e.g. all(x > 0 for x in xs))")
            return BOOL
        return bad("unsupported builtin")


def check(prog: Program) -> list[VeriError]:
    return Checker(prog).run()


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value, line):
        self.value, self.line = value, line


def copyv(v):
    return list(map(copyv, v)) if isinstance(v, list) else v


def show(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, list):
        return "[" + ", ".join(map(show, v)) + "]"
    return str(v)


MAX_RANGE = 100_000


class Interp:
    def __init__(self, prog: Program, fuel: int = 200_000, max_depth: int = 120):
        self.prog, self.fuel, self.max_depth, self.depth = prog, fuel, max_depth, 0

    def tick(self, line):
        self.fuel -= 1
        if self.fuel < 0:
            raise VeriError("timeout", line, "execution budget exhausted (infinite loop or too slow?)")

    def call(self, name, args, line=0):
        f = self.prog.funcs[name]
        self.depth += 1
        if self.depth > self.max_depth:
            raise VeriError("recursion_limit", line, f"recursion deeper than {self.max_depth} calls in '{name}'")
        try:
            env = [{pn: copyv(a) for (pn, _), a in zip(f.params, args)}]
            entry = {pn: copyv(a) for (pn, _), a in zip(f.params, args)}
            argtxt = ", ".join(f"{pn}={show(a)}" for (pn, _), a in zip(f.params, args))
            for c in f.contracts:
                if c.kind == "requires" and not self.eval(c.cond, [entry]):
                    raise VeriError("requires_violation", c.line, f"precondition of '{name}' failed: `{c.text}` with {argtxt}", called_from=line)
            try:
                self.block(f.body, env)
            except _Return as r:
                result, rline = r.value, r.line
            else:  # cannot happen once check() has passed
                raise VeriError("missing_return", f.line, f"'{name}' finished without returning")
            for c in f.contracts:
                if c.kind == "ensures" and not self.eval(c.cond, [entry, {"result": result}]):
                    raise VeriError("ensures_violation", c.line,
                                    f"postcondition of '{name}' failed: `{c.text}` with {argtxt}, result={show(result)} (returned at line {rline})")
            return result
        finally:
            self.depth -= 1

    def block(self, body, env):
        env.append({})
        try:
            for s in body:
                self.stmt(s, env)
        finally:
            env.pop()

    def find(self, name, env):
        for sc in reversed(env):
            if name in sc:
                return sc
        raise VeriError("runtime_error", 0, f"unbound variable '{name}'")

    def stmt(self, s, env):
        self.tick(s.line)
        if isinstance(s, Let):
            env[-1][s.name] = copyv(self.eval(s.value, env))
        elif isinstance(s, Assign):
            sc = self.find(s.name, env)
            v = copyv(self.eval(s.value, env))
            if s.index is None:
                sc[s.name] = v
            else:
                lst = sc[s.name]
                i = self.eval(s.index, env)
                self.check_index(lst, i, s.line)
                lst[i] = v
        elif isinstance(s, Append):
            self.find(s.name, env)[s.name].append(copyv(self.eval(s.value, env)))
        elif isinstance(s, If):
            for cond, body in s.branches:
                if self.eval(cond, env):
                    self.block(body, env)
                    return
            self.block(s.orelse, env)
        elif isinstance(s, While):
            while self.eval(s.cond, env):
                self.tick(s.line)
                try:
                    self.block(s.body, env)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(s, For):
            for v in copyv(self.eval(s.it, env)):
                self.tick(s.line)
                env.append({s.var: v})
                try:
                    self.block(s.body, env)
                except _Break:
                    break
                except _Continue:
                    continue
                finally:
                    env.pop()
        elif isinstance(s, Return):
            raise _Return(copyv(self.eval(s.value, env)), s.line)
        elif isinstance(s, Assert):
            if not self.eval(s.cond, env):
                raise VeriError("assert_violation", s.line, "assertion failed")
        elif isinstance(s, Break):
            raise _Break()
        elif isinstance(s, Continue):
            raise _Continue()

    def check_index(self, lst, i, line):
        if not 0 <= i < len(lst):
            hint = " (negative indexes are not allowed in Veri)" if i < 0 else ""
            raise VeriError("index_error", line, f"index {i} out of range for list of length {len(lst)}{hint}")

    def eval(self, e, env):
        if isinstance(e, Num):
            return e.value
        if isinstance(e, BoolLit):
            return e.value
        if isinstance(e, Name):
            return self.find(e.id, env)[e.id]
        if isinstance(e, ListLit):
            return [self.eval(x, env) for x in e.elts]
        if isinstance(e, Comp):
            out = []
            for v in self.eval(e.it, env):
                self.tick(e.line)
                env.append({e.var: v})
                try:
                    if e.cond is None or self.eval(e.cond, env):
                        out.append(self.eval(e.elt, env))
                finally:
                    env.pop()
            return out
        if isinstance(e, BinOp):
            a, b = self.eval(e.left, env), self.eval(e.right, env)
            if e.op == "+":
                if isinstance(a, list):
                    self.fuel -= len(a) + len(b)
                return a + b
            if e.op == "-":
                return a - b
            if e.op == "*":
                r = a * b
                if abs(r) > 10 ** 30:
                    raise VeriError("runtime_error", e.line, "integer overflow (|value| > 10^30)")
                return r
            if b == 0:
                raise VeriError("zero_division", e.line, f"'{e.op}' by zero")
            return a // b if e.op == "//" else a % b
        if isinstance(e, Unary):
            v = self.eval(e.operand, env)
            return (not v) if e.op == "not" else -v
        if isinstance(e, BoolOp):
            a = self.eval(e.left, env)
            if e.op == "and":
                return a and self.eval(e.right, env)
            return a or self.eval(e.right, env)
        if isinstance(e, Compare):
            a = self.eval(e.first, env)
            for op, rx in zip(e.ops, e.rest):
                b = self.eval(rx, env)
                ok = {"==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b, "<=": lambda: a <= b,
                      ">": lambda: a > b, ">=": lambda: a >= b, "in": lambda: a in b, "not in": lambda: a not in b}[op]()
                if not ok:
                    return False
                a = b
            return True
        if isinstance(e, Ternary):
            return self.eval(e.then, env) if self.eval(e.cond, env) else self.eval(e.orelse, env)
        if isinstance(e, Index):
            lst, i = self.eval(e.target, env), self.eval(e.index, env)
            self.check_index(lst, i, e.line)
            return lst[i]
        if isinstance(e, Slice):
            lst = self.eval(e.target, env)
            lo = 0 if e.lo is None else self.eval(e.lo, env)
            hi = len(lst) if e.hi is None else self.eval(e.hi, env)
            if lo < 0 or hi < 0:
                raise VeriError("index_error", e.line, f"negative slice bound [{lo}:{hi}] is not allowed in Veri")
            return lst[lo:hi]
        if isinstance(e, Call):
            args = [self.eval(a, env) for a in e.args]
            if e.func in self.prog.funcs:
                return self.call(e.func, args, e.line)
            return self.builtin(e.func, args, e.line)
        raise VeriError("runtime_error", e.line, f"cannot evaluate {type(e).__name__}")

    def builtin(self, name, a, line):
        if name == "len":
            return len(a[0])
        if name == "abs":
            return abs(a[0])
        if name in ("min", "max"):
            xs = a[0] if len(a) == 1 else a
            if not xs:
                raise VeriError("runtime_error", line, f"{name}() of an empty list")
            return min(xs) if name == "min" else max(xs)
        if name == "sum":
            return sum(a[0])
        if name == "sorted":
            self.fuel -= len(a[0])
            return sorted(a[0])
        if name == "reversed":
            return list(reversed(a[0]))
        if name == "range":
            if len(a) == 3 and a[2] == 0:
                raise VeriError("runtime_error", line, "range() step must not be zero")
            r = range(*a)
            if len(r) > MAX_RANGE:
                raise VeriError("runtime_error", line, f"range() too large ({len(r)} elements)")
            self.fuel -= len(r)
            return list(r)
        if name == "all":
            return all(a[0])
        if name == "any":
            return any(a[0])
        raise VeriError("runtime_error", line, f"unknown builtin {name}")


def call(prog: Program, name: str, args: list, fuel: int = 200_000):
    try:
        return Interp(prog, fuel).call(name, args)
    except RecursionError:
        raise VeriError("recursion_limit", 0, "recursion too deep")


# ---------------------------------------------------------------------------
# Convenience entry points
# ---------------------------------------------------------------------------


def analyze(src: str) -> dict:
    """Parse + static check. {ok, stage, errors:[...], program}"""
    try:
        prog = parse(src)
    except VeriError as e:
        return {"ok": False, "stage": "parse", "errors": [e.to_dict()], "program": None}
    except RecursionError:
        return {"ok": False, "stage": "parse", "errors": [{"kind": "parse_error", "line": 0, "message": "expression nested too deeply"}], "program": None}
    errs = check(prog)
    if errs:
        return {"ok": False, "stage": "check", "errors": [e.to_dict() for e in errs], "program": prog}
    return {"ok": True, "stage": "ok", "errors": [], "program": prog}


def main(argv):
    """python veri.py file.veri [function arg1 arg2 ...]  (args as JSON)
       python veri.py summarize file.veri [--json out.json]  (static summary of every function)"""
    if len(argv) > 1 and argv[1] == "summarize":
        import veri_summary  # imported lazily: needs z3
        return veri_summary.main(argv[2:])
    src = open(argv[1]).read()
    res = analyze(src)
    if not res["ok"]:
        print(json.dumps({"ok": False, "errors": res["errors"]}, indent=2))
        return 1
    if len(argv) > 2:
        try:
            v = call(res["program"], argv[2], [json.loads(x) for x in argv[3:]])
            print(json.dumps({"ok": True, "result": v}))
        except VeriError as e:
            print(json.dumps({"ok": False, "errors": [e.to_dict()]}, indent=2))
            return 1
    else:
        print(json.dumps({"ok": True, "functions": list(res["program"].funcs)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
