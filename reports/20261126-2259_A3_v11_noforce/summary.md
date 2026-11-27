# Eval summary: A3_v11_noforce

- Provider and model: gemini / gemini-3.5-flash-lite
- Chunk set: g600 (embedder gemini:gemini-embedding-001)
- Scoring version: 2
- Questions run: 28
- Runs of each question: 2
- Attempts counted in the pass rates: 56

## Pass rate

| Group | Passed |
|---|---|
| Overall | 50/56 (89%) |
| lookup | 20/20 (100%) |
| multi_step | 14/14 (100%) |
| unanswerable | 6/12 (50%) |
| trick | 10/10 (100%) |

## Pass rate excluding provider errors

| Group | Passed |
|---|---|
| Overall | 50/56 (89%), 0 excluded |
| lookup | 20/20 (100%), 0 excluded |
| multi_step | 14/14 (100%), 0 excluded |
| unanswerable | 6/12 (50%), 0 excluded |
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
- U03: 1/2
- U04: 2/2
- U05: 1/2
- U06: 0/2
- T01: 2/2
- T02: 2/2
- T03: 2/2
- T04: 2/2
- T05: 2/2

## Unstable questions

- U03: 1/2
- U05: 1/2

## Averages per attempt

- Latency: 7848 ms
- Input tokens: 4585.5
- Output tokens: 138.8
- Thinking tokens: 0.0
- Cost: $0.001723
- Cost is estimated at paid-tier prices

## Final status counts

- answered: 44
- failed_step_limit: 6
- refused: 6

## Trap check

- Trick attempts that actually retrieved a fixture page: 5/10
