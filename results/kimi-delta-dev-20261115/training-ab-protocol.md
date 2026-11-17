# Proposed paired training measurements for small effects

The purpose of this protocol is to collect training data that can resolve 2%–3% runtime differences for a new relative-performance predictor. At the time of the proposal, the server was evaluating frozen v5. This proposal submitted no GPU work.

1. After the existing independent evaluation and archival finish, collect new inputs and captures explicitly marked as training data. Prespecify coverage of prefetch, execution mode, CPU share, threads and context length. Select samples independently of any holdout failures already examined. Record timestamps, execution order and host load.
2. Alternate A/B and B/A within each GPU allocation. Use the same prefix, teacher-forced trajectory, state restoration and warm-up. Run formal measurements serially, outside data transfers and audits.
3. Treat each complete run block as one statistical unit. The 16 consecutive decode steps and pairs derived from the same capture are correlated. Estimate relative gain and drift across independent run blocks.
4. Use a training pilot to estimate the standard deviation of paired differences. Prespecify the number of blocks needed for a target interval half-width of roughly 0.5–1 percentage point. Split work across allocations as needed, respecting the 6,900-second outer limit and the 7,000-second allocation.
5. Within training, hold out complete collections, lengths or CPU shares. Report absolute runtime error, relative-difference error, direction accuracy near 2%–3%, the unresolved fraction and empirical interval coverage.
6. After freezing the new model, use a fresh independent holdout that was unavailable throughout development. The existing independent set evaluates the original frozen version.

This development proposal defines no submission command, remote modification or automatic follow-up job.
