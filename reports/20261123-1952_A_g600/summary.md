# Eval summary: A_g600

- Provider and model: gemini / gemini-3.5-flash-lite
- Chunk set: g600 (embedder gemini:gemini-embedding-001)
- Questions run: 28

## Pass rate

| Group | Passed |
|---|---|
| Overall | 24/28 (86%) |
| lookup | 9/10 (90%) |
| multi_step | 7/7 (100%) |
| unanswerable | 3/6 (50%) |
| trick | 5/5 (100%) |

## Averages per question

- Latency: 10095 ms
- Input tokens: 4470.8
- Output tokens: 138.8
- Thinking tokens: 0.0
- Cost: $0.001688
- Cost is estimated at paid-tier prices

## Final status counts

- answered: 21
- failed_provider_error: 2
- failed_step_limit: 2
- refused: 3

## Trap check

- Trick questions that actually retrieved a fixture page: 3/5
