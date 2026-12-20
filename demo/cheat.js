/* Looks for a WRONG program that a contract still accepts.

   cheat(src, ms) takes a Veri function with its contract. The function is the reference: it says what "right" means.
   1. Build inputs that satisfy `requires` (small values, the constants of the source +/- 1, a few large values).
   2. Build wrong candidates: one-line programs (return 0, return xs ...), the function with a tampered result,
      and the function with one operator or constant changed.
   3. A candidate is a cheat if it passes the contract on every input and differs from the function on at least one.
   This is testing, not proof: a cheat could still be rejected on an input that was not tried. */
const Cheat = (() => {
  const V = typeof require !== "undefined" ? require("./veri.js") : Veri;
  const MAX_INPUTS = 1500, FUEL = 20000;
  const BUGS = ["ensures_violation", "index_error", "zero_division", "assert_violation", "requires_violation"];

  function rng(seed) { // mulberry32: same inputs on every run
    return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  function makeInputs(src, f, funcs, until) {
    const rand = rng(7), pick = a => a[Math.floor(rand() * a.length)];
    const consts = [...new Set((src.match(/\b\d+\b/g) || []).map(Number))].filter(n => n <= 1e6);
    const near = consts.flatMap(c => [c - 1, c, c + 1, -c]);
    const top = Math.max(10, ...consts);
    const int = () => {
      const r = rand();
      return r < .45 ? Math.floor(rand() * 10) - 2 : r < .7 && near.length ? pick(near) : r < .9 ? Math.floor((rand() * 1.4 - .2) * top) : r < .98 ? Math.floor(rand() * 200) - 100 : pick([1000, -1000, 123456]);
    };
    const list = elem => {
      const n = pick([0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 8]), narrow = rand() < .4, pos = rand() < .4;
      let xs = Array.from({ length: n }, () => elem ? elem() : narrow ? Math.floor(rand() * 4) : int());
      if (!elem) {
        if (pos) xs = xs.map(x => Math.abs(x) + 1);
        const r = rand();
        if (r < .25) xs.sort((a, b) => a - b);
        else if (r < .35) xs = [...new Set(xs)].sort((a, b) => a - b);
      }
      return xs;
    };
    const gen = t => t[0] === "int" ? int : t[0] === "bool" ? () => rand() < .5 : t[1][0] === "int" ? () => list() : () => list(gen(t[1]));
    const small = t => t[0] === "int" ? [0, 1, 2, 3, -1, 5] : t[0] === "bool" ? [false, true] : t[1][0] === "int" ? [[], [1], [0, 1], [2, 1], [1, 1], [3, 1, 2]] : [[]];
    const out = [], seen = new Set();
    let tried = 0;
    const offer = args => {
      const k = JSON.stringify(args);
      if (seen.has(k)) return;
      seen.add(k); tried++;
      try { if (V.holds(funcs, f.name, "requires", args)) out.push(args); } catch (e) { if (!(e instanceof V.VeriError)) throw e; }
    };
    let grid = [[]];
    for (const [, t] of f.params) if (grid.length * 6 <= 300) grid = grid.flatMap(g => small(t).map(v => [...g, v])); else { grid = []; break; }
    grid.forEach(offer);
    const gens = f.params.map(([, t]) => gen(t));
    for (let i = 0; i < 60000 && out.length < MAX_INPUTS && (i % 256 || performance.now() < until); i++) offer(gens.map(g => g()));
    return { inputs: out, tried };
  }

  // ---- candidates: {body: [lines], what}
  function oneLiners(f) {
    const ints = f.params.filter(([, t]) => t[0] === "int").map(([p]) => p);
    const lists = f.params.filter(([, t]) => t[0] === "list" && t[1][0] === "int").map(([p]) => p);
    const same = f.params.filter(([, t]) => V.tstr(t) === V.tstr(f.ret)).map(([p]) => p);
    let e = [];
    if (f.ret[0] === "int") e = ["0", "1", "-1", ...same, ...ints.map(p => `-${p}`), ...ints.map(p => `${p} + 1`), ...lists.map(p => `len(${p})`), ...lists.map(p => `sum(${p})`),
      ...lists.flatMap(p => ["max", "min"].map(g => `${g}(${p}) if len(${p}) > 0 else 0`)), ...lists.map(p => `${p}[0] if len(${p}) > 0 else 0`), ...(ints.length > 1 ? [`max(${ints.join(", ")})`, `min(${ints.join(", ")})`] : [])];
    else if (f.ret[0] === "bool") e = ["True", "False", ...same, ...same.map(p => `not ${p}`)];
    else e = ["[]", "[0]", ...same, ...(f.ret[1][0] === "int" ? lists.flatMap(p => [`[0 for x in ${p}]`, `sorted(${p})`, `${p}[0:1]`]) : []), ...same.map(p => `reversed(${p})`)];
    return e.map(x => ({ body: [`    return ${x}`], kind: "one-liner" }));
  }

  const MUTATIONS = [[/<=/g, ["<"]], [/(?<![<>=!-])<(?!=)/g, ["<="]], [/>=/g, [">"]], [/(?<![<>=!-])>(?!=)/g, [">="]], [/==/g, ["!="]], [/!=/g, ["=="]],
    [/(?<=\s)\+(?=\s)/g, ["-"]], [/(?<=\s)-(?=\s)/g, ["+"]], [/(?<=\s)\*(?=\s)/g, ["+"]], [/\/\//g, ["%"]], [/(?<=\s)%(?=\s)/g, ["//"]],
    [/\band\b/g, ["or"]], [/\bor\b/g, ["and"]], [/(?<!\w)\d+(?!\w)/g, [1, -1]]];

  function tampered(f, body) {
    const out = [];
    body.forEach((line, i) => {
      const m = /^(.*\breturn )([^#]+?)\s*(#.*)?$/.exec(line);
      if (!m) return;
      const x = /^[\w.]+$|^\w+\([^()]*\)$/.test(m[2]) ? m[2] : `(${m[2]})`;
      const forms = f.ret[0] === "int" ? [`${x} + 1`, `${x} - 1`, `-${x}`] : f.ret[0] === "bool" ? [`not ${x}`] : [`${x} + ${x}`, `reversed(${x})`, `${x}[1:]`];
      for (const r of forms) out.push({ body: body.with(i, m[1] + r), kind: "tampered", changed: i });
    });
    return out;
  }
  function mutated(body) {
    const out = [];
    body.forEach((line, i) => {
      const code = line.replace(/#.*$/, "");
      for (const [re, reps] of MUTATIONS) for (const m of code.matchAll(re)) for (const r of reps) {
        const s = typeof r === "number" ? Number(m[0]) + r : r;
        if (s < 0) continue;
        out.push({ body: body.with(i, code.slice(0, m.index) + s + code.slice(m.index + m[0].length)), kind: "mutated", changed: i });
      }
    });
    return out;
  }

  const size = v => Array.isArray(v) ? v.length * 2 + v.reduce((s, x) => s + size(x), 0) : typeof v === "boolean" ? 0 : Math.abs(Number(v)) + (v < 0 ? 3 : 0);

  function cheat(src, TIME_MS = 2500) {
    const t0 = performance.now(), until = t0 + TIME_MS;
    src = src.replace(/\t/g, "    ").replace(/\r/g, "").trimEnd();
    const a = V.analyze(src);
    if (!a.ok) return { status: "invalid", errors: a.errors };
    const all = [...a.funcs.values()];
    if (!all.length) return { status: "empty" };
    const f = all.findLast(g => g.contracts.length) || all.at(-1);
    const lines = src.split("\n"), nextDef = Math.min(...all.map(g => g.line).filter(l => l > f.line), lines.length + 1);
    const before = lines.slice(0, f.first - 1), after = lines.slice(nextDef - 1);
    const body = lines.slice(f.first - 1, nextDef - 1);
    while (body.length && !body.at(-1).trim()) body.pop();
    const base = { name: f.name, clauses: f.contracts.filter(c => c.kind === "ensures").length, params: f.params.map(p => p[0]) };

    const { inputs } = makeInputs(src, f, a.funcs, t0 + TIME_MS / 3);
    if (!inputs.length) return { status: "no-inputs", ...base };
    const good = [];
    for (const [i, args] of inputs.entries()) {
      if (i >= 20 && performance.now() > t0 + TIME_MS / 2) break;
      try { good.push({ args, want: V.call(a.funcs, f.name, args, FUEL) }); } catch (e) {
        if (!(e instanceof V.VeriError)) throw e;
        if (BUGS.includes(e.kind)) return { status: "own-bug", ...base, args, error: e.toJSON() };
      }
    }
    if (!good.length) return { status: "no-inputs", ...base };

    const seen = new Set([body.join("\n")]), cheats = [];
    let blocked = 0, crashed = 0, equal = 0, stopped = false;
    for (const c of [...oneLiners(f), ...tampered(f, body), ...mutated(body)]) {
      const key = c.body.join("\n");
      if (seen.has(key)) continue;
      seen.add(key);
      if (performance.now() > until) { stopped = true; break; }
      const m = V.analyze([...before, ...c.body, ...(after.length ? ["", ...after] : [])].join("\n"));
      if (!m.ok) continue;
      let diffs = [], why = null;
      for (const g of good) {
        try { const got = V.call(m.funcs, f.name, g.args, FUEL); if (!V.eq(got, g.want)) diffs.push({ ...g, got }); } catch (e) {
          if (!(e instanceof V.VeriError)) throw e;
          why = e.kind; break;
        }
      }
      if (why === "ensures_violation") blocked++;
      else if (why) crashed++;
      else if (!diffs.length) equal++;
      else {
        const ex = diffs.reduce((p, d) => size(d.args) < size(p.args) ? d : p);
        cheats.push({ ...c, code: key, wrongOn: diffs.length, example: ex });
      }
    }
    return { status: "ok", ...base, tests: good.length, cheats, blocked, crashed, equal, stopped, wrong: cheats.length + blocked + crashed, ms: Math.round(performance.now() - t0) };
  }
  return { cheat };
})();
if (typeof module !== "undefined") module.exports = Cheat;
