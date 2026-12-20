/* The examples of the demo. `add` holds the clauses that close the gaps, one at a time. */
const EXAMPLES = [
  { name: "Sort a list", code: `def sort_list(xs: list[int]) -> list[int]:
    ensures all(result[i] <= result[i + 1] for i in range(len(result) - 1))
    return sorted(xs)`,
    add: ["ensures len(result) == len(xs)", "ensures all(sum([1 for y in result if y == x]) == sum([1 for y in xs if y == x]) for x in xs)"] },
  { name: "Speeding fine", code: `def fine(speed: int, limit: int) -> int:
    requires speed >= 0 and limit >= 10 and limit <= 130
    ensures result >= 0 and result <= 600
    let excess: int = speed - limit
    if excess <= 0:
        return 0
    if excess <= 20:
        return 150
    return 600`,
    add: ["ensures speed <= limit or result > 0", "ensures speed > limit or result == 0", "ensures speed <= limit + 20 or result == 600", "ensures speed <= limit or speed > limit + 20 or result == 150"] },
  { name: "Reverse a list", code: `def reverse_list(xs: list[int]) -> list[int]:
    ensures len(result) == len(xs)
    let out: list[int] = []
    for x in xs:
        out = [x] + out
    return out`,
    add: ["ensures all(result[i] == xs[len(xs) - 1 - i] for i in range(len(xs)))"] },
  { name: "Largest value", code: `def largest(xs: list[int]) -> int:
    requires len(xs) > 0
    ensures all(result >= x for x in xs)
    let best: int = xs[0]
    for x in xs:
        if x > best:
            best = x
    return best`,
    add: ["ensures result in xs"] },
  { name: "Common divisor", code: `def gcd(a: int, b: int) -> int:
    requires a > 0 and b > 0 and a <= 500 and b <= 500
    ensures a % result == 0 and b % result == 0
    let x: int = a
    let y: int = b
    while y > 0:
        let r: int = x % y
        x = y
        y = r
    return x`,
    add: ["ensures result > 0", "ensures not any(a % d == 0 and b % d == 0 for d in range(result + 1, a + 1))"] },
  { name: "Count distinct", code: `def count_distinct(xs: list[int]) -> int:
    ensures result >= 0 and result <= len(xs)
    let seen: list[int] = []
    for x in xs:
        if x not in seen:
            seen.append(x)
    return len(seen)`,
    add: ["ensures len(xs) == 0 or result >= 1", "ensures result == len([i for i in range(len(xs)) if xs[i] not in xs[0:i]])"] },
];
/* Adds clauses after the last contract line of a source. */
function addClauses(src, clauses) {
  const lines = src.split("\n");
  let at = lines.findLastIndex(l => /^\s*(requires|ensures)\b/.test(l));
  if (at < 0) at = lines.findIndex(l => /^def /.test(l));
  lines.splice(at + 1, 0, ...clauses.map(c => "    " + c));
  return lines.join("\n");
}
if (typeof module !== "undefined") { module.exports = EXAMPLES; EXAMPLES.build = (p, k) => addClauses(p.code, p.add.slice(0, k)); }
