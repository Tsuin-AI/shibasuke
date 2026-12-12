"""Phase-4 cron scheduling package (CRON-03/CRON-08).

`scheduler.executor.run_job` is the single standalone, adapter-aware work
function both the in-process tick loop (a later plan) and the secret-gated
trigger endpoint (a later plan) call — neither inlines the work
(04-CONTEXT.md "Decouple execution from triggering").
"""
