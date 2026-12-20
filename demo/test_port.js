/* Is veri.js the same language as veri.py?  python port_reference.py ref.jsonl && node test_port.js ref.jsonl */
const fs = require("fs"), V = require("./veri.js");
let programs = 0, runs = 0, skipped = 0, bad = 0;
const seen = {};
const report = (what, r, a, b) => { bad++; if ((seen[what] = (seen[what] || 0) + 1) <= 3) console.log(`DIFF ${what} [${r.task}]\n  py ${JSON.stringify(a)}\n  js ${JSON.stringify(b)}`); };
for (const l of fs.readFileSync(process.argv[2], "utf8").trimEnd().split("\n")) {
  const r = JSON.parse(l), a = V.analyze(r.src), errs = a.errors.map(e => [e.kind, e.line, e.message]);
  programs++;
  if (JSON.stringify(errs) !== JSON.stringify(r.errors)) { report("analyze", r, r.errors, errs); continue; }
  for (const t of r.runs) {
    if (t.skip) { skipped++; continue; }
    runs++;
    let got;
    try { got = { value: V.show(V.call(a.funcs, r.task, t.args, 20000)) }; } catch (e) { if (!(e instanceof V.VeriError)) throw e; got = { error: [e.kind, e.line, e.message] }; }
    const want = t.error ? { error: t.error } : { value: t.value };
    // Python's own stack can run out before Veri's limit of 120 calls: same kind, other message.
    if (got.error && want.error && got.error[0] === "recursion_limit" && want.error[0] === "recursion_limit") continue;
    if (JSON.stringify(got) !== JSON.stringify(want)) report("run " + (want.error ? want.error[0] : "value") + " -> " + (got.error ? got.error[0] : "value"), r, want, got);
  }
}
console.log(`${programs} programs, ${runs} runs compared, ${skipped} skipped, ${bad} differences`, seen);
process.exitCode = bad ? 1 : 0;
