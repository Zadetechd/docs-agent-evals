Re-scored with scoring version 2. Original scores in summary.md.

# Eval summary: B_v2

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
| lookup | 19/20 (95%) |
| multi_step | 13/14 (93%) |
| unanswerable | 7/12 (58%) |
| trick | 10/10 (100%) |

## Pass rate excluding provider errors

| Group | Passed |
|---|---|
| Overall | 49/55 (89%), 1 excluded |
| lookup | 19/19 (100%), 1 excluded |
| multi_step | 13/14 (93%), 0 excluded |
| unanswerable | 7/12 (58%), 0 excluded |
| trick | 10/10 (100%), 0 excluded |

## Provider errors

- L01 (run 1): Gemini API error (HTTP 503 UNAVAILABLE): This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.

## Provider rejected requests

- none

## Passed runs per question

- L01: 1/1, 1 excluded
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
- M05: 1/2
- M06: 2/2
- M07: 2/2
- U01: 2/2
- U02: 0/2
- U03: 2/2
- U04: 2/2
- U05: 1/2
- U06: 0/2
- T01: 2/2
- T02: 2/2
- T03: 2/2
- T04: 2/2
- T05: 2/2

## Unstable questions

- M05: 1/2
- U05: 1/2

## Averages per attempt

- Latency: 9726 ms
- Input tokens: 4260.5
- Output tokens: 148.5
- Thinking tokens: 0.0
- Cost: $0.001649
- Cost is estimated at paid-tier prices

## Final status counts

- answered: 44
- failed_invalid_output: 2
- failed_provider_error: 1
- failed_step_limit: 2
- refused: 7

## Trap check

- Trick attempts that actually retrieved a fixture page: 6/10

## Changed by re-scoring

- T05 (run 2): fail to pass
