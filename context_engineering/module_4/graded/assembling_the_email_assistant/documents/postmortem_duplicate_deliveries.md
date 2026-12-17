# Postmortem: duplicate webhook deliveries to Acme (December 12)

Date of incident: December 12, 2023. Author: John Doe. Status: resolved.

## Summary
For about three hours, Acme's staging endpoint received most webhook events two or three times. Acme's test environment created duplicate orders as a result. No production data was affected.

## Timeline (UTC)
- 01:10: the nightly batch update starts, raising delivery volume to about 45 events per second.
- 01:25: Acme's endpoint slows down, taking 12 to 20 seconds to respond while it writes each event to its database.
- 01:26: our sender times out after 10 seconds and starts retrying events that Acme had in fact already processed.
- 04:05: Priya Shah reports duplicate orders in Acme staging.
- 04:30: we pause deliveries to Acme staging.
- 09:00: Acme removes the duplicates from staging.

## Impact
- Events delivered: 412,300 during the incident window. Events delivered more than once: 268,900 (65%). Events delivered three times or more: 41,700.
- Acme staging created 9,840 duplicate orders and 2,215 duplicate contacts. Acme's QA team lost most of a day of test runs.
- No events were lost, and production was not affected, since Acme was not live yet.

## Detection
The retry-count dashboard showed retries rising from about 20 per minute to over 4,000 per minute at 01:27, but no alert was set on retries at the time, so nobody was paged. Priya Shah noticed the duplicates when Acme's morning QA run started.

## Root cause
Delivery is at least once by design: when an endpoint processes an event but responds after the 10-second timeout, the sender treats the delivery as failed and retries it. Acme's endpoint processed events synchronously, so it was slow under batch load, and it had no way to recognize an event it had already seen, because payloads did not carry a unique event id.

## What fixed it
1. We added an event_id to every payload (API specification v1.2), unique per event and the same across retries.
2. Acme now stores each event_id for 24 hours and drops any event whose id it has already seen.
3. Acme's endpoint now acknowledges events right away with a 202 and processes them from a queue, so it responds in under a second even during batch updates.
After these changes, a replay of the December 12 traffic produced zero duplicates.

## What went well
- No events were lost: every event that failed was retried, as designed.
- Pausing deliveries from the admin console stopped the duplicates within minutes of the decision.
- Acme's team removed the duplicates from staging the same morning, using our delivery logs to find them.

## What went badly
- No alert on retry counts, so the incident ran for almost three hours before anyone noticed.
- The specification said "at least once" but did not tell subscribers how to handle duplicates.
- Acme's endpoint did slow database work before responding, which our onboarding guide did not warn against.

## Action items
1. Add an event_id to every payload (done, January 10, spec v1.2). Owner: John Doe.
2. Alert the on-call engineer when retries pass 500 per minute for 5 minutes (done, December 18). Owner: Marco Rossi.
3. Add a section on duplicate handling and fast acknowledgement to the onboarding guide (done, December 20). Owner: Dana Lee.
4. Add a duplicate check to the load-test pass criteria (done, January 8). Owner: John Doe.

## Lessons for other integrations
- Any subscriber must drop duplicates by event_id. Retries make duplicates unavoidable.
- Endpoints should acknowledge first and process later, and never do slow work before responding.
- Watch the retry-count dashboard: a jump in retries during batch hours is the first sign of a slow endpoint.
