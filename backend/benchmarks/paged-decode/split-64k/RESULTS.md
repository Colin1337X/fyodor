# Single-stream decode

Selected model **FAIL**
Unsloth reference **UNVERIFIED**


| Build | Workload | Context | Trials | Median tok/s | p95 ms | Status | Reason |
|---|---|---:|---:|---:|---:|---|---|
| fork-host-ffn | prose | 65536 | 5 | 3.01 | 367.08 | FAIL | Median below 30 tok/s |
| fork-host-ffn | code | 65536 | 5 | 3.02 | 376.17 | FAIL | Median below 30 tok/s |
| fork-host-ffn | retrieval | 65536 | 5 | 3.00 | 346.37 | FAIL | Median below 30 tok/s |
