# Platform team roadmap: Q1 2024


## Goals
1. Ship the Acme Corp integration, including webhooks, by the end of January.
2. Start the Globex billing integration in February, reusing the webhook delivery service built for Acme.
3. Cut the p95 latency of the sync endpoints from 800 ms to 400 ms.
4. Move the delivery service's queue to a managed service, so the team stops running its own brokers.

## January
- Acme webhooks: delivery January 26, cut-over January 27-28.
- Sync endpoint profiling: find the three slowest queries and fix them.

## February
- Globex billing integration: kickoff February 5. Globex needs webhooks for invoice events, with the same delivery guarantees as Acme.
- Managed queue: run it alongside the current brokers for two weeks.

## March
- Managed queue: switch over and retire the old brokers.
- Sync endpoints: reach the 400 ms p95 target.

## Staffing
The team is John Doe, Dana Lee, and Marco Rossi. One engineer from the Globex team helps with the Acme load test in late January.
