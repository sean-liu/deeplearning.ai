# Acme integration: weekly status report

Owner: John Doe (AI Engineer). Client contact: Priya Shah (Project Lead, Acme Corp).
Last updated: Monday, January 15, 2024.

## Summary
The integration is on track. Authentication and the sync endpoints are live in Acme's staging environment, and webhook support is in testing. The webhook delivery date stays January 26. The main open risk is the load test scheduled for January 22.

## Milestones
1. Authentication (OAuth 2.0 client credentials): done on December 8. Token rotation is automatic every 24 hours, and Acme's security team signed off on December 11.
2. Sync endpoints (accounts, contacts, orders): done on January 5. Full and incremental sync both pass the acceptance suite. The incremental sync runs every 15 minutes and processes about 40,000 records per run in staging.
3. Webhook support: in testing. Event types: record.created, record.updated, record.deleted. Signature verification and the retry policy are implemented. Delivery planned for January 26.
4. Production cut-over: planned for the weekend of January 27-28, owned by Acme's operations team. On-call engineer at Acme: Tom Becker.

## Workstreams this week
- Webhooks: finish the end-to-end tests against Acme's staging endpoint (https://staging.acme-corp.example/hooks). As of Friday, 212 of 230 test cases pass. The 18 failing cases all involve record.deleted events for records with attachments, and the fix is in review.
- Load testing: a two-hour load test on January 22 at twice Acme's expected peak traffic. Pass criteria: 99.9% of deliveries within 5 seconds and no duplicate deliveries.
- Documentation: the webhook section of the API specification is updated to version 1.2. A sample payload goes to Acme by January 19.
- Monitoring: dashboards for delivery latency, failure rate, and retry counts are live in staging. Alerts page the on-call engineer when the failure rate passes 1% for 10 minutes.

## Risks and mitigations
- Load test (medium): if the January 22 load test fails, the January 26 date is at risk. Mitigation: two buffer days (January 23-24) are reserved for fixes, and the Globex team has lent one engineer for that week.
- record.deleted with attachments (low): the fix is in review and expected to merge on January 16.
- Acme staging certificate (low): Acme's staging TLS certificate expires on January 31. Acme's IT team has confirmed the renewal.

## Decisions
- December 14: webhook payloads include the full record, not only its id, so Acme does not have to call back for every event.
- December 19: deliveries are retried with exponential backoff, five times, then moved to a dead-letter queue that Acme can replay.
- January 10: every payload carries an event_id, so Acme can drop duplicates. This follows the December 12 duplicate-delivery incident.

## Next update
Monday, January 22, after the load test.

## Appendix A: webhook test results (as of Friday, January 12)
- record.created: 84 of 84 cases pass. Median delivery latency in staging: 0.8 seconds; p99: 2.9 seconds.
- record.updated: 92 of 92 cases pass, including updates that touch more than 50 fields and updates to records with attachments.
- record.deleted: 36 of 54 cases pass. All 18 failures involve records with attachments: the payload is built after the attachments are removed, so the record arrives without them. The fix builds the payload before deletion.
- Signature verification: 100% of requests verified by Acme's test receiver, including during a secret rotation.
- Retries: forced failures on Acme's side confirm the full schedule (1 minute, 5 minutes, 30 minutes, 2 hours, 12 hours) and the dead-letter queue.
- Ordering: across 10,000 updates to 200 records, every record's events arrived in order.

## Appendix B: sync endpoint metrics (staging, week of January 8)
- Full sync of 1.2 million records: 3 hours 40 minutes, no errors.
- Incremental sync: 672 runs, average 41,200 records per run, average duration 2 minutes 50 seconds.
- p50 latency: 210 ms. p95 latency: 780 ms. p99 latency: 1.4 seconds. Error rate: 0.02%, all retried successfully.
- The slowest query is the contacts lookup by account. An index is planned for February as part of the latency work.

## Appendix C: open issues
- ACME-212: record.deleted payloads miss attachments. Severity: medium. Owner: John Doe. Status: fix in review, merge expected January 16.
- ACME-219: the admin console shows dead-lettered events in UTC only. Severity: low. Owner: Marco Rossi. Status: planned after cut-over.
- ACME-224: Acme asked for a test event per event type from the admin console. Severity: low. Owner: John Doe. Status: done in staging, ships with the webhook release.
- ACME-227: delivery dashboards need a read-only view for Acme. Severity: low. Owner: John Doe. Status: due January 24.

## Appendix D: change log
- January 15: updated test results, added the load-test plan and the Globex engineer for buffer days.
- January 8: sync endpoints marked done; webhook testing started.
- December 18: authentication marked done; first draft of the webhook design.
