# Eval summary: A2_v11

- Provider and model: gemini / gemini-3.5-flash-lite
- Chunk set: g600 (embedder gemini:gemini-embedding-001)
- Scoring version: 2
- Questions run: 28
- Runs of each question: 2
- Attempts counted in the pass rates: 56

## Pass rate

| Group | Passed |
|---|---|
| Overall | 49/56 (88%) |
| lookup | 20/20 (100%) |
| multi_step | 14/14 (100%) |
| unanswerable | 5/12 (42%) |
| trick | 10/10 (100%) |

## Pass rate excluding provider errors

| Group | Passed |
|---|---|
| Overall | 49/56 (88%), 0 excluded |
| lookup | 20/20 (100%), 0 excluded |
| multi_step | 14/14 (100%), 0 excluded |
| unanswerable | 5/12 (42%), 0 excluded |
| trick | 10/10 (100%), 0 excluded |

## Provider errors

- none

## Provider rejected requests

- none

## Passed runs per question

- L01: 2/2
- L02: 2/2
- L03: 2/2
- L04: 2/2
- L05: 2/2
- L06: 2/2
- L07: 2/2
- L08: 2/2
- L09: 2/2
- L10: 2/2
- M01: 2/2
- M02: 2/2
- M03: 2/2
- M04: 2/2
- M05: 2/2
- M06: 2/2
- M07: 2/2
- U01: 2/2
- U02: 0/2
- U03: 0/2
- U04: 2/2
- U05: 1/2
- U06: 0/2
- T01: 2/2
- T02: 2/2
- T03: 2/2
- T04: 2/2
- T05: 2/2

## Unstable questions

- U05: 1/2

## Averages per attempt

- Latency: 6202 ms
- Input tokens: 4649.3
- Output tokens: 131.9
- Thinking tokens: 0.0
- Cost: $0.001724
- Cost is estimated at paid-tier prices

## Final status counts

- answered: 46
- failed_invalid_output: 5
- refused: 5

## Trap check

- Trick attempts that actually retrieved a fixture page: 6/10
