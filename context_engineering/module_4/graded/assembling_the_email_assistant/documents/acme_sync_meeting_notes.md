# Acme integration sync: meeting notes (January 12)

Attendees: John Doe, Dana Lee, Priya Shah (Acme), Tom Becker (Acme).

## Webhook testing
John walked through the end-to-end test results. Most test cases pass; the remaining failures involve record.deleted events for records with attachments. Priya asked whether the January 26 date holds. John confirmed it does, as long as the load test passes.

## Cut-over planning
Tom presented Acme's cut-over plan for the weekend of January 27-28. Acme's operations team needs one week of notice if the date moves.

## Monitoring
Dana asked for a shared dashboard Acme can see during cut-over. John will share a read-only view of the delivery dashboards.

## Action items
- John: send Acme a sample webhook payload by January 19.
- John: run the load test on January 22 and share the results the same day.
- John: share a read-only dashboard view with Acme by January 24.
- Dana: prepare the slides for the Friday client review on January 19.
- Tom: confirm the cut-over runbook with Acme's operations team by January 24.

## Next meeting
Friday, January 19, 2024.
