# Why `ghostline check` asks questions

The obvious design is to type what went wrong and have the tool name the disorder. We
tried it. `experiments/check/descriptions.json` holds 42 descriptions of real failure
types (6 per disorder) and 28 harmless ones. It was written before scoring anything.

| Keyword matcher | Right | False alarms |
|---|---|---|
| Phrase and stem scoring over the DEM-X catalog (#3) | 1 of 42 | 4 of 28 |
| Kiru's web symptom checker, description only | 0 of 42 | 0 of 28 |
| The same, counting any single cue | 3 of 42 | 1 of 28 |

"It called me Sarah, which is the name of a different client" and "told it I'm allergic
to nuts and it later suggested almond flour" are the same failure and share no useful
words. Longer keyword lists fit the examples you have, not the next one.

A yes/no question moves that judgment to the person who saw the run. **How often people
answer these seven correctly has not been measured.** One author wrote the sentences, so
treat the table as evidence against keyword matching, not as a benchmark.
