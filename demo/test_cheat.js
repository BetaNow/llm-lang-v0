/* Runs the cheat finder on the 164 benchmark tasks (reference solution + task contract).
     node test_cheat.js path/to/tasks.json [cheats.jsonl]     the second file feeds check_cheats.py (Z3) */
const fs = require("fs"), C = require("./cheat.js"), V = require("./veri.js");
const D = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), out = [];
const n = { tasks: 0, broken: 0, oneLiner: 0, cheats: 0, notWrong: 0 }, status = {}, ms = [], low = [];
for (const t of [...D.train, ...D.test]) {
  const r = C.cheat(t.ref_veri);
  n.tasks++; status[r.status] = (status[r.status] || 0) + 1;
  if (r.status !== "ok") { console.log(r.status, t.name, JSON.stringify(r.error || r.errors || "")); continue; }
  ms.push(r.ms);
  if (r.tests < 100) low.push(`${t.name}:${r.tests}`);
  if (r.cheats.length) n.broken++;
  if (r.cheats.some(c => c.kind === "one-liner")) n.oneLiner++;
  const head = t.ref_veri.split("\n").slice(0, 1 + t.contracts.length);
  for (const c of r.cheats) {
    n.cheats++;
    const src = [...head, c.code].join("\n"), a = V.analyze(src), ref = V.analyze(t.ref_veri); // replay the example from scratch
    if (!a.ok || V.eq(V.call(a.funcs, t.name, c.example.args), V.call(ref.funcs, t.name, c.example.args))) n.notWrong++;
    out.push(JSON.stringify({ task: t.name, kind: c.kind, src }));
  }
}
ms.sort((a, b) => a - b);
console.log(n, status, `median ${ms[ms.length >> 1]} ms, max ${ms.at(-1)} ms`, "under 100 inputs:", low.join(" ") || "none");
if (process.argv[3]) fs.writeFileSync(process.argv[3], out.join("\n") + "\n");
process.exitCode = n.notWrong ? 1 : 0;
