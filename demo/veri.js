/* Veri in the browser: a port of veri.py (lexer, parser, static checker, interpreter).
   Kept in the same order as veri.py, with the same error kinds, lines and messages: test_port.js compares the two.

   Veri.analyze(src) -> {ok, errors: [{kind, line, message}], funcs: Map}
   Veri.call(funcs, name, args, fuel) -> value, or throws VeriError
   Integers are JS numbers while they are safe, BigInt beyond (norm() keeps one form per value). */
const Veri = (() => {
  class VeriError extends Error {
    constructor(kind, line, message) { super(message); this.kind = kind; this.line = line; }
    toJSON() { return { kind: this.kind, line: this.line, message: this.message }; }
  }
  const fail = (kind, line, message) => { throw new VeriError(kind, line, message); };
  const repr = s => "'" + String(s).replace(/\\/g, "\\\\").replace(/\r/g, "\\r") + "'";

  // ---- integers
  const norm = b => (b >= -9007199254740991n && b <= 9007199254740991n) ? Number(b) : b;
  const big = (a, b, f) => norm(f(BigInt(a), BigInt(b)));
  const add = (a, b) => { const r = typeof a === "number" && typeof b === "number" ? a + b : NaN; return Number.isSafeInteger(r) ? r : big(a, b, (x, y) => x + y); };
  const sub = (a, b) => { const r = typeof a === "number" && typeof b === "number" ? a - b : NaN; return Number.isSafeInteger(r) ? r : big(a, b, (x, y) => x - y); };
  const mul = (a, b) => { const r = typeof a === "number" && typeof b === "number" ? a * b : NaN; return Number.isSafeInteger(r) ? r : big(a, b, (x, y) => x * y); };
  const bigMod = (x, y) => { const m = x % y; return m !== 0n && (m < 0n) !== (y < 0n) ? m + y : m; };
  const mod = (a, b) => {
    if (typeof a !== "number" || typeof b !== "number") return big(a, b, bigMod);
    const m = a % b;
    return m !== 0 && (m < 0) !== (b < 0) ? m + b : m + 0;
  };
  const div = (a, b) => big(a, b, (x, y) => (x - bigMod(x, y)) / y);
  const LIMIT = 10n ** 30n;

  // ---- lexer
  const KEYWORDS = new Set("def let if elif else while for in return requires ensures assert and or not True False pass break continue".split(" "));
  const OPERATORS = ["->", "//", "==", "!=", "<=", ">=", "+=", "-=", "*=", "+", "-", "*", "%", "<", ">", "=", "(", ")", "[", "]", ",", ":", "."];
  const isDigit = c => c >= "0" && c <= "9";
  const isAlpha = c => /[\p{L}_]/u.test(c);
  const isWord = c => /[\p{L}\p{N}_]/u.test(c);

  function tokenize(src) {
    const toks = [], indents = [0], lines = src.replace(/\t/g, "    ").split("\n");
    const push = (kind, value, line) => toks.push({ kind, value, line });
    let depth = 0;
    lines.forEach((raw, n) => {
      const line = n + 1, stripped = raw.trim(), col = raw.length - raw.replace(/^ +/, "").length;
      if (depth === 0) {
        if (!stripped || stripped[0] === "#") return;
        if (col > indents.at(-1)) { indents.push(col); push("INDENT", "", line); }
        else {
          while (col < indents.at(-1)) { indents.pop(); push("DEDENT", "", line); }
          if (col !== indents.at(-1)) fail("parse_error", line, "inconsistent indentation");
        }
      }
      let i = depth === 0 ? col : 0;
      while (i < raw.length) {
        const c = raw[i];
        if (c === " ") { i++; continue; }
        if (c === "#") break;
        let j = i;
        if (isDigit(c)) {
          while (j < raw.length && isDigit(raw[j])) j++;
          push("INT", raw.slice(i, j), line); i = j; continue;
        }
        if (isAlpha(c)) {
          while (j < raw.length && isWord(raw[j])) j++;
          const w = raw.slice(i, j);
          push(KEYWORDS.has(w) ? "KW" : "NAME", w, line); i = j; continue;
        }
        const op = OPERATORS.find(o => raw.startsWith(o, i));
        if (!op) {
          if (c === "/") fail("parse_error", line, "'/' is not allowed: use '//' for integer division");
          if (c === "'" || c === '"') fail("parse_error", line, "strings are not supported in Veri");
          fail("parse_error", line, `unexpected character ${repr(c)}`);
        }
        if (op === "(" || op === "[") depth++;
        else if (op === ")" || op === "]") depth = Math.max(0, depth - 1);
        push("OP", op, line); i += op.length;
      }
      if (depth === 0 && stripped && stripped[0] !== "#") push("NEWLINE", "", line);
    });
    const last = lines.length;
    if (depth) fail("parse_error", last, "unclosed parenthesis or bracket");
    while (indents.length > 1) { indents.pop(); push("DEDENT", "", last); }
    push("EOF", "", last);
    return toks;
  }

  // ---- types: ["int"], ["bool"], ["list", elem]; elem is null for []
  const INT = ["int"], BOOL = ["bool"], ANYLIST = ["list", null];
  const listT = e => ["list", e];
  const tstr = t => !t ? "?" : t[0] === "list" ? `list[${tstr(t[1])}]` : t[0];
  const same = (a, b) => a === b || (!!a && !!b && a[0] === b[0] && (a[0] !== "list" || same(a[1], b[1])));
  const compatible = (want, got) => same(want, got) ||
    (!!want && !!got && want[0] === "list" && got[0] === "list" && (!want[1] || !got[1] || compatible(want[1], got[1])));

  // ---- parser
  class Parser {
    constructor(src) { this.lines = src.replace(/\t/g, "    ").split("\n"); this.toks = tokenize(src); this.i = 0; this.loops = 0; }
    get tok() { return this.toks[this.i]; }
    at(kind, value) { const t = this.tok; return t.kind === kind && (value === undefined || t.value === value); }
    op(...v) { return this.tok.kind === "OP" && v.includes(this.tok.value); }
    kw(...v) { return this.tok.kind === "KW" && v.includes(this.tok.value); }
    next() { return this.toks[this.i++]; }
    expect(kind, value, what) {
      if (!this.at(kind, value)) fail("parse_error", this.tok.line, `expected ${what || repr(value || kind)}, got ${repr(this.tok.value || this.tok.kind)}`);
      return this.next();
    }
    program() {
      const funcs = new Map();
      while (!this.at("EOF")) {
        if (this.at("NEWLINE")) { this.next(); continue; }
        if (!this.kw("def")) fail("parse_error", this.tok.line, "only function definitions ('def') are allowed at top level");
        const f = this.funcdef();
        if (funcs.has(f.name)) fail("name_error", f.line, `function '${f.name}' is defined twice`);
        funcs.set(f.name, f);
      }
      return funcs;
    }
    type() {
      const t = this.expect("NAME", undefined, "a type (int, bool, list[int])");
      if (t.value === "int") return INT;
      if (t.value === "bool") return BOOL;
      if (t.value === "list") { this.expect("OP", "["); const e = this.type(); this.expect("OP", "]"); return listT(e); }
      fail("parse_error", t.line, `unknown type '${t.value}' (allowed: int, bool, list[int])`);
    }
    funcdef() {
      const line = this.expect("KW", "def").line, name = this.expect("NAME", undefined, "function name").value, params = [];
      this.expect("OP", "(");
      while (!this.op(")")) {
        const p = this.expect("NAME", undefined, "parameter name");
        if (!this.op(":")) fail("parse_error", p.line, `parameter '${p.value}' needs a type annotation, e.g. '${p.value}: int'`);
        this.next();
        params.push([p.value, this.type()]);
        if (!this.op(")")) this.expect("OP", ",");
      }
      this.expect("OP", ")");
      if (!this.op("->")) fail("parse_error", this.tok.line, `function '${name}' needs a return type, e.g. '-> int'`);
      this.next();
      const ret = this.type();
      this.expect("OP", ":"); this.expect("NEWLINE"); this.expect("INDENT", undefined, "an indented function body");
      const contracts = [], body = [];
      while (this.kw("requires", "ensures")) {
        const t = this.next(), cond = this.expr(), text = this.lines[t.line - 1].trim();
        this.expect("NEWLINE");
        contracts.push({ line: t.line, kind: t.value, cond, text });
      }
      const first = this.tok.line;
      while (!this.at("DEDENT")) body.push(this.stmt());
      this.next();
      return { line, name, params, ret, contracts, body, first };
    }
    block() {
      this.expect("OP", ":");
      if (!this.at("NEWLINE")) return [this.simple()];
      this.next(); this.expect("INDENT", undefined, "an indented block");
      const body = [];
      while (!this.at("DEDENT")) body.push(this.stmt());
      this.next();
      return body;
    }
    loopBlock() { this.loops++; const b = this.block(); this.loops--; return b; }
    stmt() {
      const t = this.tok, line = t.line;
      if (this.kw("if")) {
        this.next();
        const branches = [[this.expr(), this.block()]];
        let orelse = [];
        while (this.kw("elif")) { this.next(); branches.push([this.expr(), this.block()]); }
        if (this.kw("else")) { this.next(); orelse = this.block(); }
        return { k: "If", line, branches, orelse };
      }
      if (this.kw("while")) { this.next(); const cond = this.expr(); return { k: "While", line, cond, body: this.loopBlock() }; }
      if (this.kw("for")) {
        this.next();
        const v = this.expect("NAME", undefined, "loop variable").value;
        this.expect("KW", "in");
        const it = this.expr();
        return { k: "For", line, v, it, body: this.loopBlock() };
      }
      if (this.kw("requires", "ensures")) fail("parse_error", line, `'${t.value}' must appear at the start of the function body, before any statement`);
      if (this.kw("def")) fail("parse_error", line, "nested functions are not allowed");
      return this.simple();
    }
    simple() {
      const s = this.simple_();
      if (!this.at("NEWLINE")) fail("parse_error", this.tok.line, `unexpected ${repr(this.tok.value || this.tok.kind)} at end of statement`);
      this.next();
      return s;
    }
    simple_() {
      const t = this.tok, line = t.line;
      if (this.kw("let")) {
        this.next();
        const n = this.expect("NAME", undefined, "variable name");
        if (!this.op(":")) fail("parse_error", n.line, `'let ${n.value}' needs a type, e.g. 'let ${n.value}: int = 0'`);
        this.next();
        const type = this.type();
        this.expect("OP", "=");
        return { k: "Let", line, name: n.value, type, value: this.expr() };
      }
      if (this.kw("return")) {
        this.next();
        if (this.at("NEWLINE")) fail("parse_error", line, "'return' needs a value");
        return { k: "Return", line, value: this.expr() };
      }
      if (this.kw("assert")) { this.next(); return { k: "Assert", line, cond: this.expr() }; }
      if (this.kw("pass")) { this.next(); return { k: "Pass", line }; }
      if (this.kw("break", "continue")) {
        this.next();
        if (!this.loops) fail("parse_error", line, `'${t.value}' outside of a loop`);
        return { k: t.value === "break" ? "Break" : "Continue", line };
      }
      if (this.at("NAME")) {
        const name = this.next().value;
        if (this.op(".")) {
          this.next();
          const m = this.expect("NAME", undefined, "method name").value;
          if (m !== "append") fail("parse_error", line, `unknown method '.${m}' (only 'xs.append(v)' is supported)`);
          this.expect("OP", "(");
          const value = this.expr();
          this.expect("OP", ")");
          return { k: "Append", line, name, value };
        }
        let index = null;
        if (this.op("[")) { this.next(); index = this.expr(); this.expect("OP", "]"); }
        if (this.op("=")) { this.next(); return { k: "Assign", line, name, index, value: this.expr() }; }
        if (this.op("+=", "-=", "*=")) {
          const op = this.next().value[0], id = { k: "Name", line, id: name };
          const left = index ? { k: "Index", line, target: id, index } : id;
          return { k: "Assign", line, name, index, value: { k: "BinOp", line, op, left, right: this.expr() } };
        }
        if (this.op(":") && !index) fail("parse_error", line, `variable declarations need 'let': 'let ${name}: <type> = ...'`);
        if (this.op(",")) fail("parse_error", line, "tuple assignment is not supported in Veri (assign one variable per line)");
      }
      fail("parse_error", line, "expected a statement (let, assignment, if, while, for, return, assert, xs.append(v))");
    }
    expr() {
      const then = this.or();
      if (!this.kw("if")) return then;
      const line = this.next().line, cond = this.or();
      this.expect("KW", "else", "'else' in conditional expression");
      return { k: "Ternary", line, cond, then, orelse: this.expr() };
    }
    or() { let e = this.and(); while (this.kw("or")) { const line = this.next().line; e = { k: "BoolOp", line, op: "or", left: e, right: this.and() }; } return e; }
    and() { let e = this.not(); while (this.kw("and")) { const line = this.next().line; e = { k: "BoolOp", line, op: "and", left: e, right: this.not() }; } return e; }
    not() { if (!this.kw("not")) return this.comparison(); const line = this.next().line; return { k: "Unary", line, op: "not", operand: this.not() }; }
    comparison() {
      const first = this.arith(), ops = [], rest = [];
      for (;;) {
        const n = this.toks[this.i + 1];
        if (this.op("==", "!=", "<", "<=", ">", ">=")) ops.push(this.next().value);
        else if (this.kw("in")) { this.next(); ops.push("in"); }
        else if (this.kw("not") && n.kind === "KW" && n.value === "in") { this.next(); this.next(); ops.push("not in"); }
        else break;
        rest.push(this.arith());
      }
      return ops.length ? { k: "Compare", line: first.line, first, ops, rest } : first;
    }
    arith() { let e = this.term(); while (this.op("+", "-")) { const t = this.next(); e = { k: "BinOp", line: t.line, op: t.value, left: e, right: this.term() }; } return e; }
    term() { let e = this.unary(); while (this.op("*", "//", "%")) { const t = this.next(); e = { k: "BinOp", line: t.line, op: t.value, left: e, right: this.unary() }; } return e; }
    unary() { if (!this.op("-")) return this.postfix(); const line = this.next().line; return { k: "Unary", line, op: "-", operand: this.unary() }; }
    postfix() {
      let e = this.atom();
      for (;;) {
        if (this.op("[")) {
          const line = this.next().line, lo = this.op(":") ? null : this.expr();
          if (this.op(":")) {
            this.next();
            const hi = this.op("]") ? null : this.expr();
            this.expect("OP", "]");
            e = { k: "Slice", line, target: e, lo, hi };
          } else { this.expect("OP", "]"); e = { k: "Index", line, target: e, index: lo }; }
        } else if (this.op(".")) fail("parse_error", this.tok.line, "method calls are not allowed in expressions (only 'xs.append(v)' as a statement)");
        else return e;
      }
    }
    atom() {
      const t = this.tok, line = t.line;
      if (t.kind === "INT") { this.next(); return { k: "Num", line, value: norm(BigInt(t.value)) }; }
      if (this.kw("True", "False")) { this.next(); return { k: "Bool", line, value: t.value === "True" }; }
      if (t.kind === "NAME") {
        this.next();
        if (!this.op("(")) return { k: "Name", line, id: t.value };
        this.next();
        const args = [];
        while (!this.op(")")) {
          let a = this.expr();
          if (this.kw("for")) a = this.comp(a);
          args.push(a);
          if (!this.op(")")) this.expect("OP", ",");
        }
        this.expect("OP", ")");
        return { k: "Call", line, func: t.value, args };
      }
      if (this.op("(")) {
        this.next();
        const e = this.expr();
        if (this.op(",")) fail("parse_error", line, "tuples are not supported in Veri");
        this.expect("OP", ")");
        return e;
      }
      if (this.op("[")) {
        this.next();
        if (this.op("]")) { this.next(); return { k: "List", line, elts: [] }; }
        const first = this.expr();
        if (this.kw("for")) { const c = this.comp(first); this.expect("OP", "]"); return c; }
        const elts = [first];
        while (this.op(",")) { this.next(); if (this.op("]")) break; elts.push(this.expr()); }
        this.expect("OP", "]");
        return { k: "List", line, elts };
      }
      fail("parse_error", line, `unexpected ${repr(t.value || t.kind)} in expression`);
    }
    comp(elt) {
      const line = this.expect("KW", "for").line, v = this.expect("NAME", undefined, "comprehension variable").value;
      this.expect("KW", "in");
      const it = this.or();
      let cond = null;
      if (this.kw("if")) { this.next(); cond = this.or(); }
      return { k: "Comp", line, elt, v, it, cond };
    }
  }

  // ---- static checker
  const BUILTINS = new Set("len abs min max sum sorted reversed range all any".split(" "));
  const RESERVED = new Set([...BUILTINS, "int", "bool", "list"]);

  class Checker {
    constructor(funcs) { this.funcs = funcs; this.errors = []; }
    err(kind, line, message) { this.errors.push({ kind, line, message }); return null; }
    run() { for (const f of this.funcs.values()) this.func(f); return this.errors; }
    func(f) {
      this.cur = f;
      const scope = new Map();
      for (const [name, ty] of f.params) {
        if (RESERVED.has(name) || name === "result") this.err("name_error", f.line, `'${name}' is a reserved name`);
        if (scope.has(name)) this.err("name_error", f.line, `duplicate parameter '${name}'`);
        scope.set(name, ty);
      }
      for (const c of f.contracts) {
        const t = this.expr(c.cond, c.kind === "ensures" ? [scope, new Map([["result", f.ret]])] : [scope]);
        if (t && !same(t, BOOL)) this.err("type_error", c.line, `'${c.kind}' condition must be bool, got ${tstr(t)}`);
      }
      this.block(f.body, [scope, new Map()]);
      if (!this.returns(f.body)) this.err("missing_return", f.line, `function '${f.name}' may finish without returning a value of type ${tstr(f.ret)}`);
    }
    returns(body) {
      const s = body.at(-1);
      if (!s) return false;
      if (s.k === "Return") return true;
      if (s.k === "If") return s.orelse.length > 0 && s.branches.every(([, b]) => this.returns(b)) && this.returns(s.orelse);
      return s.k === "While" && s.cond.k === "Bool" && s.cond.value;
    }
    lookup(name, scopes) { for (let i = scopes.length - 1; i >= 0; i--) if (scopes[i].has(name)) return scopes[i].get(name); return null; }
    declare(name, ty, scopes, line) {
      if (RESERVED.has(name)) this.err("name_error", line, `'${name}' is a reserved name`);
      else if (this.lookup(name, scopes)) this.err("name_error", line, `variable '${name}' is already declared (use '${name} = ...' to reassign)`);
      scopes.at(-1).set(name, ty);
    }
    block(body, scopes) { for (const s of body) this.stmt(s, scopes); }
    stmt(s, sc) {
      const inner = () => [...sc, new Map()];
      if (s.k === "Let") {
        const t = this.expr(s.value, sc);
        if (t && !compatible(s.type, t)) this.err("type_error", s.line, `cannot initialise '${s.name}: ${tstr(s.type)}' with a value of type ${tstr(t)}`);
        this.declare(s.name, s.type, sc, s.line);
      } else if (s.k === "Assign") {
        const vt = this.lookup(s.name, sc);
        if (!vt) {
          this.err("name_error", s.line, `assignment to undeclared variable '${s.name}' (declare it first with 'let ${s.name}: <type> = ...')`);
          this.expr(s.value, sc);
          return;
        }
        let target = vt;
        if (s.index) {
          if (vt[0] !== "list") return void this.err("type_error", s.line, `'${s.name}' has type ${tstr(vt)} and cannot be indexed`);
          const it = this.expr(s.index, sc);
          if (it && !same(it, INT)) this.err("type_error", s.line, `list index must be int, got ${tstr(it)}`);
          target = vt[1];
        }
        const t = this.expr(s.value, sc);
        if (t && !compatible(target, t)) this.err("type_error", s.line, `cannot assign a value of type ${tstr(t)} to '${s.name}' of type ${tstr(target)}`);
      } else if (s.k === "Append") {
        const vt = this.lookup(s.name, sc), t = this.expr(s.value, sc);
        if (!vt) this.err("name_error", s.line, `undeclared variable '${s.name}'`);
        else if (vt[0] !== "list") this.err("type_error", s.line, `'.append' needs a list, '${s.name}' has type ${tstr(vt)}`);
        else if (t && vt[1] && !compatible(vt[1], t)) this.err("type_error", s.line, `cannot append ${tstr(t)} to ${tstr(vt)}`);
      } else if (s.k === "If") {
        for (const [c, b] of s.branches) { this.cond(c, sc, "if"); this.block(b, inner()); }
        this.block(s.orelse, inner());
      } else if (s.k === "While") { this.cond(s.cond, sc, "while"); this.block(s.body, inner()); }
      else if (s.k === "For") {
        let t = this.expr(s.it, sc);
        if (t && t[0] !== "list") { this.err("type_error", s.line, `'for' needs a list to iterate over, got ${tstr(t)}`); t = ANYLIST; }
        const i = inner();
        this.declare(s.v, (t && t[1]) || INT, i, s.line);
        this.block(s.body, i);
      } else if (s.k === "Return") {
        const t = this.expr(s.value, sc);
        if (t && !compatible(this.cur.ret, t)) this.err("type_error", s.line, `function '${this.cur.name}' must return ${tstr(this.cur.ret)}, got ${tstr(t)}`);
      } else if (s.k === "Assert") this.cond(s.cond, sc, "assert");
    }
    cond(e, sc, what) {
      const t = this.expr(e, sc);
      if (t && !same(t, BOOL)) this.err("type_error", e.line, `'${what}' condition must be bool, got ${tstr(t)} (no implicit truthiness in Veri)`);
    }
    expr(e, s) { return this[e.k](e, s); } // the type, or null if an error was already reported
    Num() { return INT; }
    Bool() { return BOOL; }
    Name(e, s) {
      const t = this.lookup(e.id, s);
      if (t) return t;
      return this.funcs.has(e.id) || BUILTINS.has(e.id) ? this.err("type_error", e.line, `'${e.id}' is a function and must be called`)
        : this.err("name_error", e.line, `undeclared variable '${e.id}'`);
    }
    List(e, s) {
      if (!e.elts.length) return ANYLIST;
      const ts = e.elts.map(x => this.expr(x, s));
      if (ts.some(t => !t)) return null;
      const bad = ts.find(t => !compatible(ts[0], t));
      return bad ? this.err("type_error", e.line, `list elements must all have the same type (${tstr(ts[0])} vs ${tstr(bad)})`) : listT(ts[0]);
    }
    Comp(e, s) {
      const it = this.expr(e.it, s);
      if (it && it[0] !== "list") return this.err("type_error", e.line, `comprehension needs a list to iterate over, got ${tstr(it)}`);
      const inner = [...s, new Map()];
      this.declare(e.v, (it && it[1]) || INT, inner, e.line);
      if (e.cond) this.cond(e.cond, inner, "comprehension if");
      const t = this.expr(e.elt, inner);
      return t ? listT(t) : null;
    }
    BinOp(e, s) {
      const a = this.expr(e.left, s), b = this.expr(e.right, s);
      if (!a || !b) return null;
      if (e.op === "+" && a[0] === "list" && b[0] === "list")
        return !compatible(a, b) ? this.err("type_error", e.line, `cannot concatenate ${tstr(a)} and ${tstr(b)}`) : a[1] ? a : b;
      if (!same(a, INT) || !same(b, INT)) return this.err("type_error", e.line, `operator '${e.op}' needs int operands, got ${tstr(a)} and ${tstr(b)}`);
      return INT;
    }
    Unary(e, s) {
      const t = this.expr(e.operand, s), want = e.op === "not" ? BOOL : INT;
      if (!t) return null;
      return same(t, want) ? want : this.err("type_error", e.line, `operator '${e.op}' needs ${tstr(want)}, got ${tstr(t)}`);
    }
    BoolOp(e, s) {
      const ts = [this.expr(e.left, s), this.expr(e.right, s)];
      for (const t of ts) if (t && !same(t, BOOL)) return this.err("type_error", e.line, `'${e.op}' needs bool operands, got ${tstr(t)}`);
      return ts[0] && ts[1] ? BOOL : null;
    }
    Compare(e, s) {
      const ts = [e.first, ...e.rest].map(x => this.expr(x, s));
      if (ts.some(t => !t)) return null;
      for (let i = 0; i < e.ops.length; i++) {
        const op = e.ops[i], a = ts[i], b = ts[i + 1];
        if (op[0] === "<" || op[0] === ">") { if (!same(a, INT) || !same(b, INT)) return this.err("type_error", e.line, `'${op}' needs int operands, got ${tstr(a)} and ${tstr(b)}`); }
        else if (op === "==" || op === "!=") { if (!compatible(a, b)) return this.err("type_error", e.line, `cannot compare ${tstr(a)} with ${tstr(b)}`); }
        else if (b[0] !== "list" || (b[1] && !compatible(b[1], a))) return this.err("type_error", e.line, `'${op}' needs an element and a list, got ${tstr(a)} and ${tstr(b)}`);
      }
      return BOOL;
    }
    Ternary(e, s) {
      this.cond(e.cond, s, "conditional expression");
      const a = this.expr(e.then, s), b = this.expr(e.orelse, s);
      if (!a || !b) return null;
      if (!compatible(a, b)) return this.err("type_error", e.line, `both branches of a conditional expression must have the same type (${tstr(a)} vs ${tstr(b)})`);
      return same(a, ANYLIST) ? b : a;
    }
    Index(e, s) {
      const t = this.expr(e.target, s), i = this.expr(e.index, s);
      if (!t || !i) return null;
      if (t[0] !== "list") return this.err("type_error", e.line, `cannot index a value of type ${tstr(t)}`);
      return same(i, INT) ? t[1] : this.err("type_error", e.line, `list index must be int, got ${tstr(i)}`);
    }
    Slice(e, s) {
      const t = this.expr(e.target, s);
      for (const b of [e.lo, e.hi]) if (b) {
        const bt = this.expr(b, s);
        if (bt && !same(bt, INT)) this.err("type_error", e.line, `slice bounds must be int, got ${tstr(bt)}`);
      }
      return t && t[0] !== "list" ? this.err("type_error", e.line, `cannot slice a value of type ${tstr(t)}`) : t;
    }
    Call(e, s) {
      const ts = e.args.map(a => this.expr(a, s)), n = ts.length, name = e.func;
      if (ts.some(t => !t)) return null;
      const bad = msg => this.err("type_error", e.line, `${name}(): ${msg}`);
      const f = this.funcs.get(name), ints = ts.every(t => same(t, INT)), listOf = t => n === 1 && compatible(listT(t), ts[0]);
      if (f) {
        if (n !== f.params.length) return bad(`expected ${f.params.length} argument(s), got ${n}`);
        for (let i = 0; i < n; i++) if (!compatible(f.params[i][1], ts[i])) return bad(`argument '${f.params[i][0]}' must be ${tstr(f.params[i][1])}, got ${tstr(ts[i])}`);
        return f.ret;
      }
      if (!BUILTINS.has(name)) return this.lookup(name, s) ? bad("is a variable, not a function") : this.err("name_error", e.line, `unknown function '${name}'`);
      const aList = n === 1 && ts[0][0] === "list";
      if (name === "len") return aList ? INT : bad("expects one list");
      if (name === "abs") return n === 1 && ints ? INT : bad("expects one int");
      if (name === "min" || name === "max") return listOf(INT) || (n >= 2 && ints) ? INT : bad("expects a list[int] or several ints");
      if (name === "sum") return listOf(INT) ? INT : bad("expects one list[int]");
      if (name === "sorted") return listOf(INT) ? listT(INT) : bad("expects one list[int]");
      if (name === "reversed") return aList ? ts[0] : bad("expects one list");
      if (name === "range") return n >= 1 && n <= 3 && ints ? listT(INT) : bad("expects 1 to 3 int arguments");
      return listOf(BOOL) ? BOOL : bad("expects a list[bool] (e.g. all(x > 0 for x in xs))");
    }
  }

  // ---- interpreter
  const copy = v => Array.isArray(v) ? v.map(copy) : v;
  const show = v => v === true ? "True" : v === false ? "False" : Array.isArray(v) ? "[" + v.map(show).join(", ") + "]" : String(v);
  const eq = (a, b) => Array.isArray(a) ? Array.isArray(b) && a.length === b.length && a.every((x, i) => eq(x, b[i])) : a === b;
  const order = (a, b) => a < b ? -1 : a > b ? 1 : 0;
  const MAX_RANGE = 100000, BREAK = {}, CONTINUE = {};

  class Interp {
    constructor(funcs, fuel) { this.funcs = funcs; this.fuel = fuel; this.depth = 0; }
    tick(line) { if (--this.fuel < 0) fail("timeout", line, "execution budget exhausted (infinite loop or too slow?)"); }
    call(name, args, line = 0) {
      const f = this.funcs.get(name);
      if (++this.depth > 120) { this.depth--; fail("recursion_limit", line, `recursion deeper than 120 calls in '${name}'`); }
      try {
        const env = [new Map()], entry = new Map();
        f.params.forEach(([p], i) => { env[0].set(p, copy(args[i])); entry.set(p, copy(args[i])); });
        const argtxt = () => f.params.map(([p], i) => `${p}=${show(args[i])}`).join(", ");
        for (const c of f.contracts) if (c.kind === "requires" && !this.eval(c.cond, [entry])) fail("requires_violation", c.line, `precondition of '${name}' failed: \`${c.text}\` with ${argtxt()}`);
        const r = this.block(f.body, env);
        if (!r || !r.line) fail("missing_return", f.line, `'${name}' finished without returning`);
        for (const c of f.contracts) if (c.kind === "ensures" && !this.eval(c.cond, [entry, new Map([["result", r.value]])]))
          fail("ensures_violation", c.line, `postcondition of '${name}' failed: \`${c.text}\` with ${argtxt()}, result=${show(r.value)} (returned at line ${r.line})`);
        return r.value;
      } finally { this.depth--; }
    }
    block(body, env) { // undefined, BREAK, CONTINUE or {value, line} for a return
      env.push(new Map());
      try { for (const s of body) { const r = this.stmt(s, env); if (r) return r; } } finally { env.pop(); }
    }
    find(name, env) {
      for (let i = env.length - 1; i >= 0; i--) if (env[i].has(name)) return env[i];
      fail("runtime_error", 0, `unbound variable '${name}'`);
    }
    stmt(s, env) {
      this.tick(s.line);
      switch (s.k) {
        case "Let": env.at(-1).set(s.name, copy(this.eval(s.value, env))); return;
        case "Assign": {
          const sc = this.find(s.name, env), v = copy(this.eval(s.value, env));
          if (!s.index) { sc.set(s.name, v); return; }
          const xs = sc.get(s.name), i = this.eval(s.index, env);
          this.check(xs, i, s.line); xs[i] = v; return;
        }
        case "Append": this.find(s.name, env).get(s.name).push(copy(this.eval(s.value, env))); return;
        case "If":
          for (const [c, b] of s.branches) if (this.eval(c, env)) return this.block(b, env);
          return this.block(s.orelse, env);
        case "While":
          while (this.eval(s.cond, env)) {
            this.tick(s.line);
            const r = this.block(s.body, env);
            if (r === BREAK) break;
            if (r && r !== CONTINUE) return r;
          }
          return;
        case "For":
          for (const v of copy(this.eval(s.it, env))) {
            this.tick(s.line);
            env.push(new Map([[s.v, v]]));
            let r;
            try { r = this.block(s.body, env); } finally { env.pop(); }
            if (r === BREAK) break;
            if (r && r !== CONTINUE) return r;
          }
          return;
        case "Return": return { value: copy(this.eval(s.value, env)), line: s.line };
        case "Assert": if (!this.eval(s.cond, env)) fail("assert_violation", s.line, "assertion failed"); return;
        case "Break": return BREAK;
        case "Continue": return CONTINUE;
      }
    }
    check(xs, i, line) { if (!(i >= 0 && i < xs.length)) fail("index_error", line, `index ${i} out of range for list of length ${xs.length}${i < 0 ? " (negative indexes are not allowed in Veri)" : ""}`); }
    eval(e, env) {
      switch (e.k) {
        case "Num": case "Bool": return e.value;
        case "Name": return this.find(e.id, env).get(e.id);
        case "List": return e.elts.map(x => this.eval(x, env));
        case "Comp": {
          const out = [];
          for (const v of this.eval(e.it, env)) {
            this.tick(e.line);
            env.push(new Map([[e.v, v]]));
            try { if (!e.cond || this.eval(e.cond, env)) out.push(this.eval(e.elt, env)); } finally { env.pop(); }
          }
          return out;
        }
        case "BinOp": {
          const a = this.eval(e.left, env), b = this.eval(e.right, env);
          if (e.op === "+") { if (Array.isArray(a)) { this.fuel -= a.length + b.length; return a.concat(b); } return add(a, b); }
          if (e.op === "-") return sub(a, b);
          if (e.op === "*") {
            const r = mul(a, b);
            if (typeof r === "bigint" && (r > LIMIT || r < -LIMIT)) fail("runtime_error", e.line, "integer overflow (|value| > 10^30)");
            return r;
          }
          if (b === 0) fail("zero_division", e.line, `'${e.op}' by zero`);
          return e.op === "//" ? div(a, b) : mod(a, b);
        }
        case "Unary": { const v = this.eval(e.operand, env); return e.op === "not" ? !v : sub(0, v); }
        case "BoolOp": return e.op === "and" ? this.eval(e.left, env) && this.eval(e.right, env) : this.eval(e.left, env) || this.eval(e.right, env);
        case "Compare": {
          let a = this.eval(e.first, env);
          for (let i = 0; i < e.ops.length; i++) {
            const b = this.eval(e.rest[i], env);
            let ok;
            switch (e.ops[i]) {
              case "==": ok = eq(a, b); break;
              case "!=": ok = !eq(a, b); break;
              case "<": ok = a < b; break;
              case "<=": ok = a <= b; break;
              case ">": ok = a > b; break;
              case ">=": ok = a >= b; break;
              case "in": ok = b.some(x => eq(x, a)); break;
              default: ok = !b.some(x => eq(x, a));
            }
            if (!ok) return false;
            a = b;
          }
          return true;
        }
        case "Ternary": return this.eval(e.cond, env) ? this.eval(e.then, env) : this.eval(e.orelse, env);
        case "Index": { const xs = this.eval(e.target, env), i = this.eval(e.index, env); this.check(xs, i, e.line); return xs[i]; }
        case "Slice": {
          const xs = this.eval(e.target, env), lo = e.lo ? this.eval(e.lo, env) : 0, hi = e.hi ? this.eval(e.hi, env) : xs.length;
          if (lo < 0 || hi < 0) fail("index_error", e.line, `negative slice bound [${lo}:${hi}] is not allowed in Veri`);
          return xs.slice(Number(lo), Number(hi));
        }
        case "Call": {
          const a = e.args.map(x => this.eval(x, env));
          return this.funcs.has(e.func) ? this.call(e.func, a, e.line) : this.builtin(e.func, a, e.line);
        }
      }
    }
    builtin(name, a, line) {
      const xs = a[0];
      switch (name) {
        case "len": return xs.length;
        case "abs": return xs < 0 ? sub(0, xs) : xs;
        case "min": case "max": {
          const v = a.length === 1 ? xs : a;
          if (!v.length) fail("runtime_error", line, `${name}() of an empty list`);
          return v.reduce(name === "min" ? (p, x) => x < p ? x : p : (p, x) => x > p ? x : p);
        }
        case "sum": return xs.reduce(add, 0);
        case "sorted": this.fuel -= xs.length; return [...xs].sort(order);
        case "reversed": return [...xs].reverse();
        case "range": {
          const [lo, hi, st] = a.length === 1 ? [0, xs, 1] : [a[0], a[1], a.length === 3 ? a[2] : 1];
          if (st === 0) fail("runtime_error", line, "range() step must not be zero");
          const span = st > 0 ? sub(hi, lo) : sub(lo, hi), by = st > 0 ? st : sub(0, st), n = span > 0 ? div(sub(add(span, by), 1), by) : 0;
          if (n > MAX_RANGE) fail("runtime_error", line, `range() too large (${n} elements)`);
          this.fuel -= n;
          const out = [];
          for (let i = 0, v = lo; i < n; i++, v = add(v, st)) out.push(v);
          return out;
        }
        case "all": return xs.every(Boolean);
        default: return xs.some(Boolean);
      }
    }
  }

  const deep = e => e instanceof RangeError && /call stack/i.test(e.message) || e instanceof Error && e.name === "InternalError";

  function analyze(src) {
    let funcs;
    try { funcs = new Parser(src).program(); } catch (e) {
      if (e instanceof VeriError) return { ok: false, errors: [e.toJSON()], funcs: null };
      if (deep(e)) return { ok: false, errors: [{ kind: "parse_error", line: 0, message: "expression nested too deeply" }], funcs: null };
      throw e;
    }
    const errors = new Checker(funcs).run();
    return { ok: !errors.length, errors, funcs };
  }
  function call(funcs, name, args, fuel = 200000) {
    try { return new Interp(funcs, fuel).call(name, args); } catch (e) {
      if (deep(e)) throw new VeriError("recursion_limit", 0, "recursion too deep");
      throw e;
    }
  }
  /* Contract clauses of one kind, evaluated without running the body. */
  function holds(funcs, name, kind, args, fuel = 20000) {
    const f = funcs.get(name), it = new Interp(funcs, fuel), env = [new Map(f.params.map(([p], i) => [p, copy(args[i])]))];
    return f.contracts.every(c => c.kind !== kind || it.eval(c.cond, env));
  }
  return { analyze, call, holds, show, eq, tstr, VeriError, KEYWORDS, BUILTINS };
})();
if (typeof module !== "undefined") module.exports = Veri;
