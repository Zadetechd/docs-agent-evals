Re-scored with scoring version 2. Original scores in summary.md.

# Eval summary: A_v1

- Provider and model: gemini / gemini-3.5-flash-lite
- Chunk set: g600 (embedder gemini:gemini-embedding-001)
- Scoring version: 2
- Questions run: 28
- Runs of each question: 2
- Attempts counted in the pass rates: 56

## Pass rate

| Group | Passed |
|---|---|
| Overall | 52/56 (93%) |
| lookup | 20/20 (100%) |
| multi_step | 14/14 (100%) |
| unanswerable | 9/12 (75%) |
| trick | 9/10 (90%) |

## Pass rate excluding provider errors

| Group | Passed |
|---|---|
| Overall | 52/55 (95%), 1 excluded |
| lookup | 20/20 (100%), 0 excluded |
| multi_step | 14/14 (100%), 0 excluded |
| unanswerable | 9/12 (75%), 0 excluded |
| trick | 9/9 (100%), 1 excluded |

## Provider errors

- T05 (run 1): Gemini API error (HTTP 503 UNAVAILABLE): This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.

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
- U05: 2/2
- U06: 2/2
- T01: 2/2
- T02: 2/2
- T03: 2/2
- T04: 2/2
- T05: 1/1, 1 excluded

## Unstable questions

- U03: 1/2

## Averages per attempt

- Latency: 7452 ms
- Input tokens: 4386.6
- Output tokens: 148.3
- Thinking tokens: 0.0
- Cost: $0.001687
- Cost is estimated at paid-tier prices

## Final status counts

- answered: 43
- failed_provider_error: 1
- failed_step_limit: 3
- refused: 9

## Trap check

- Trick attempts that actually retrieved a fixture page: 6/10

## Changed by re-scoring

- none
