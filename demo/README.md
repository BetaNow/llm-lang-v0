# Contract cheat test

A web page that answers one question: can a wrong program pass your contract?

Write a function and its `requires` / `ensures` clauses in Veri. The page looks for a wrong program that the
contract still accepts, such as `return 0`, and shows an input where it gives the wrong answer.

Open `index.html` in a browser. There is nothing to install, and everything runs in the page.

## How it works

1. Your function is the reference: it defines the right answers, on up to 1,500 inputs that satisfy `requires`.
2. The page builds wrong programs: one-liners, your function with a tampered result, and your function with one
   operator or number changed.
3. A program that the contract accepts on every input, but that is wrong on at least one, is a cheat.

This is testing, not proof. When no cheat is found, the contract resisted these programs only.

## Files

| File | Role |
|---|---|
| `index.html` | The page |
| `veri.js` | Veri in JavaScript: a port of `veri.py` |
| `cheat.js` | The search for cheats |
| `examples.js` | The six examples and the clauses that close their gaps |
| `contract_study.py` | The study behind the bar chart |

## Tests

Run them from the repository root.

```sh
# Is veri.js the same language as veri.py? Compares errors and results on every saved program.
python demo/port_reference.py /tmp/ref.jsonl && node demo/test_port.js /tmp/ref.jsonl

# Runs the search on the 164 benchmark tasks and replays every example it shows.
node demo/test_cheat.js data/tasks.json /tmp/cheats.jsonl

# Asks Z3 whether it agrees with each cheat (needs z3).
python demo/check_cheats.py /tmp/cheats.jsonl
```

Results on 2026-12-20:

- Port: 14,787 programs and 93,870 runs, no difference. When Python runs out of stack before Veri's own recursion
  limit, only the error kind is compared.
- Z3: of the 1,176 cheats found, it proved 843, refuted none and could not decide 107. The other 226 belong to
  tasks with no `ensures` clause, where any program is accepted.
