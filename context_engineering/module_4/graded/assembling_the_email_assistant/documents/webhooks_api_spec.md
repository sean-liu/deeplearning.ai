# Webhooks API specification v1.2

Status: approved. Last updated: January 12, 2024. Owner: John Doe.

## Overview
Webhooks notify a subscriber's endpoint when a record changes. Each change produces one event, and each event is delivered as one HTTPS POST request. Subscribers register one endpoint per environment.

## Event types
- record.created: a new record was added.
- record.updated: one or more fields of a record changed.
- record.deleted: a record was deleted. The payload holds the record as it was before deletion.

## Payload format
Every request body is a JSON object with these fields:
- event_id (string): a unique id for the event, for example "evt_01HM3Z8Q4R". Use it to drop duplicate deliveries.
- event_type (string): one of the event types above.
- occurred_at (string): when the change happened, in ISO 8601 UTC.
- record (object): the full record after the change, with every field the sync endpoints return. For record.deleted, the record before deletion.
- changed_fields (list of strings): for record.updated only, the fields that changed.
Payloads are at most 256 KB. Records larger than that are sent with record set to null and a record_url to fetch them from.

Sample payload:
{
  "event_id": "evt_01HM3Z8Q4R",
  "event_type": "record.updated",
  "occurred_at": "2024-01-15T09:12:44Z",
  "record": {"id": "acc_4821", "type": "account", "name": "Northwind Traders", "status": "active", "owner": "j.chen", "updated_at": "2024-01-15T09:12:44Z"},
  "changed_fields": ["status"]
}

## Security
Every request carries an X-Signature header: an HMAC-SHA256 of the raw request body, keyed with the subscriber's signing secret and encoded in hex. Subscribers must verify the signature before processing the event, and reject requests whose X-Timestamp header is more than 5 minutes old. Signing secrets can be rotated from the admin console; during a rotation, both the old and the new secret are valid for 24 hours.

## Delivery and retries
- A delivery counts as successful when the endpoint returns a 2xx status within 10 seconds.
- Failed deliveries (timeouts, connection errors, and 5xx or 429 responses) are retried 5 times with exponential backoff: after 1 minute, 5 minutes, 30 minutes, 2 hours, and 12 hours.
- After the fifth failed retry, the event moves to a dead-letter queue. Subscribers can replay dead-lettered events from the admin console for 14 days.
- 4xx responses other than 429 are not retried.
- Delivery is at least once: an event can arrive more than once, for example when an endpoint processes it but responds after the timeout. Subscribers must drop duplicates by event_id.
- Events for the same record are delivered in order. Events for different records can arrive in any order.

## Rate limits and volume
- Expected peak volume for a typical subscriber: about 50 deliveries per second, during the nightly batch updates between 01:00 and 03:00 UTC.
- Deliveries to one endpoint are capped at 100 per second. Above that, events are queued, not dropped.
- Up to 20 deliveries to one endpoint can be in flight at a time.

## Testing
A test event can be sent from the admin console at any time. Staging and production use separate signing secrets.

## Subscription endpoints
- POST /v1/webhooks/subscriptions: registers an endpoint. Body: url (HTTPS only), event_types (list), description (optional). Returns the subscription id and its signing secret, shown only once.
- GET /v1/webhooks/subscriptions: lists the subscriptions of the authenticated account.
- PATCH /v1/webhooks/subscriptions/{id}: changes the url, the event types, or pauses deliveries (status: active or paused). Events raised while a subscription is paused are queued for up to 72 hours.
- DELETE /v1/webhooks/subscriptions/{id}: removes a subscription. Queued events are discarded.
- POST /v1/webhooks/subscriptions/{id}/rotate-secret: starts a secret rotation (see section 4).
- POST /v1/webhooks/subscriptions/{id}/test: sends a test event of the chosen type.

## Errors
- 400 invalid_url: the url is not HTTPS, or it resolves to a private address.
- 400 invalid_event_type: an event type in the list does not exist.
- 401 unauthorized: the access token is missing or expired.
- 403 forbidden: the account cannot manage webhooks. Ask an admin to grant the webhooks:manage scope.
- 404 not_found: no subscription with that id.
- 409 limit_reached: the account already has 10 subscriptions, the maximum per environment.
- 429 rate_limited: more than 60 management requests per minute. Retry after the number of seconds in the Retry-After header.

## Frequently asked questions
- Can we receive only some fields? No. Payloads always include the full record, so subscribers never need to call back. Use changed_fields to see what changed.
- Can deliveries be batched? Not in v1.2. Each event is one request. Batching is planned for v2.
- What happens during our maintenance windows? Pause the subscription, or let deliveries fail: failed deliveries are retried on the schedule in section 5, and anything still failing after 12 hours goes to the dead-letter queue, from which it can be replayed for 14 days.
- How do we test locally? Use the test endpoint above with a tunnel to your machine; staging signing secrets are separate from production ones.
- Is there an IP allowlist? Yes. Deliveries come from 203.0.113.10, 203.0.113.11, and 203.0.113.12.

## Changelog
- v1.2 (January 12, 2024): added event_id and the duplicate-handling guidance in section 5.
- v1.1 (December 19, 2023): added the retry schedule and the dead-letter queue.
- v1.0 (December 1, 2023): first version.
