import copy
import json


class Inbox:
    """
    A simulated mailbox backed by a JSON file. It holds every email in the
    file, tracks which ones are currently in the inbox, and records every
    action taken on them, so a run can be inspected after it finishes.
    """

    def __init__(self, path="inbox.json"):
        """
        Loads every email from one or more JSON files. The inbox starts empty
        until reset() places some of them in it as unread.

        Args:
            path (str | list): Path to the JSON file holding the emails, or a
                list of paths whose emails are all loaded.
        """
        self.emails = {}
        for file_path in [path] if isinstance(path, str) else path:
            with open(file_path) as f:
                self.emails.update({email["id"]: email for email in json.load(f)})
        self.reset([])

    def reset(self, email_ids):
        """
        Empties the inbox and places the given emails in it as unread, with
        no actions recorded against them.

        Args:
            email_ids (list): IDs of the emails to place in the inbox.
        """
        self.state = {
            email_id: {
                "read": False, "starred": False, "archived": False, "labels": [], "draft": None,
                "forwarded_to": [], "scheduled_reply": None, "snoozed_until": None,
                "spam": False, "unsubscribed": False,
            }
            for email_id in email_ids
        }

    def snapshot(self):
        """
        Returns a copy of every email's current state, so a run's outcome can
        be kept after the inbox is reset for the next one.

        Returns:
            state (dict): Email ID mapped to its read, starred, archived, labels, draft,
                forwarded, scheduled reply, and snoozed state.
        """
        return copy.deepcopy(self.state)

    def get_unread(self):
        """
        Returns the emails that are still unread and still in the inbox. A
        snoozed email is hidden until wake_snoozed() brings it back.

        Returns:
            emails (list): The matching email dictionaries.
        """
        return [
            self.emails[email_id]
            for email_id, state in self.state.items()
            if not state["read"] and not state["archived"] and not state["snoozed_until"] and not state["spam"]
        ]

    def read(self, email_id):
        """
        Returns one email in the inbox, in full. Reading it does not mark it
        as read; that takes mark_read().

        Args:
            email_id (str): The ID of the email to read.

        Returns:
            email (dict): The email, with its sender, subject, and body.

        Raises:
            KeyError: If the email is not in the inbox.
        """
        self._get_state(email_id)
        return self.emails[email_id]

    def star(self, email_id):
        """
        Stars an email.

        Args:
            email_id (str): The ID of the email to star.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, starred=True)
        return f"Starred '{email_id}'."

    def mark_read(self, email_id):
        """
        Marks an email as read.

        Args:
            email_id (str): The ID of the email to mark as read.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, read=True)
        return f"Marked '{email_id}' as read."

    def archive(self, email_id):
        """
        Archives an email, removing it from the inbox.

        Args:
            email_id (str): The ID of the email to archive.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, archived=True)
        return f"Archived '{email_id}'."

    def apply_label(self, email_id, label):
        """
        Applies a label to an email. Applying the same label twice has no effect.

        Args:
            email_id (str): The ID of the email to label.
            label (str): The label to apply, e.g. "Travel Expenses".

        Returns:
            message (str): Confirmation message.
        """
        labels = self._get_state(email_id)["labels"]
        if label not in labels:
            labels.append(label)
        return f"Applied label '{label}' to '{email_id}'."

    def draft_reply(self, email_id, body):
        """
        Saves a draft reply to an email. Nothing is sent.

        Args:
            email_id (str): The ID of the email to reply to.
            body (str): The text of the draft reply.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, draft=body)
        return f"Saved a draft reply to '{email_id}'."

    def forward(self, email_id, to, note=""):
        """
        Forwards an email to someone else. The email itself stays where it is.
        It can be any email received so far, including an older one found with search().

        Args:
            email_id (str): The ID of the email to forward.
            to (str): Who to forward it to, a name or an email address.
            note (str): An optional note added above the forwarded email.

        Returns:
            message (str): Confirmation message.
        """
        if email_id not in self.state and email_id in [email["id"] for email in self.search("")]:
            # An older email found with search: track it so the forward shows up, outside today's inbox
            self.state[email_id] = {
                "read": True, "starred": False, "archived": True, "labels": [], "draft": None,
                "forwarded_to": [], "scheduled_reply": None, "snoozed_until": None,
                "spam": False, "unsubscribed": False, "older": True,
            }
        self._get_state(email_id)["forwarded_to"].append({"to": to, "note": note})
        return f"Forwarded '{email_id}' to {to}."

    def schedule_send(self, email_id, body, send_at):
        """
        Schedules a reply to an email, to be sent automatically at a later time.

        Args:
            email_id (str): The ID of the email to reply to.
            body (str): The text of the reply.
            send_at (str): When to send it, e.g. "2024-01-16 09:00".

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, scheduled_reply={"body": body, "send_at": send_at})
        return f"Scheduled a reply to '{email_id}' for {send_at}."

    def snooze(self, email_id, until):
        """
        Snoozes an email: it leaves the inbox until the chosen time, and then
        comes back as unread.

        Args:
            email_id (str): The ID of the email to snooze.
            until (str): When it should come back, e.g. "2024-01-22 09:00".

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, snoozed_until=until)
        return f"Snoozed '{email_id}' until {until}."

    def wake_snoozed(self):
        """
        Brings every snoozed email back into the inbox as unread, as if its
        snooze time had passed.

        Returns:
            email_ids (list): The IDs of the emails that came back.
        """
        woken = [email_id for email_id, state in self.state.items() if state["snoozed_until"]]
        for email_id in woken:
            self._update(email_id, snoozed_until=None, read=False)
        return woken

    def search(self, query):
        """
        Searches every email received so far, in the inbox or not, for a word
        or phrase in its sender, subject, or body. An email counts as received
        once its date is no later than the newest email in the inbox.

        Args:
            query (str): The word or phrase to look for, matched case-insensitively.

        Returns:
            emails (list): The matching email dictionaries, newest first.
        """
        dates = [self.emails[email_id]["date"] for email_id in self.state]
        newest = max(dates) if dates else ""
        terms = query.lower().split()
        matches = [
            email for email in self.emails.values()
            if email["date"] <= newest
            and all(term in f"{email['from']} {email['subject']} {email['body']}".lower() for term in terms)
        ]
        return sorted(matches, key=lambda email: email["date"], reverse=True)

    def report_spam(self, email_id):
        """
        Reports an email as spam, moving it out of the inbox.

        Args:
            email_id (str): The ID of the email to report.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, spam=True)
        return f"Reported '{email_id}' as spam and moved it out of the inbox."

    def unsubscribe(self, email_id):
        """
        Unsubscribes from the mailing list that sent an email. The email
        itself stays where it is.

        Args:
            email_id (str): The ID of an email from the mailing list.

        Returns:
            message (str): Confirmation message.
        """
        self._update(email_id, unsubscribed=True)
        return f"Unsubscribed from the sender of '{email_id}'."

    def _update(self, email_id, **changes):
        """
        Records a change to an email's state.

        Args:
            email_id (str): The email being acted on.
            **changes: The state fields to set, e.g. starred=True.

        Raises:
            KeyError: If the email is not in the inbox.
        """
        self._get_state(email_id).update(changes)

    def _get_state(self, email_id):
        """
        Returns the recorded state of an email in the inbox.

        Args:
            email_id (str): The email to look up.

        Returns:
            state (dict): The email's recorded state.

        Raises:
            KeyError: If the email is not in the inbox.
        """
        if email_id not in self.state:
            raise KeyError(f"No email with id '{email_id}' in the inbox.")
        return self.state[email_id]

###################################################
############### Running an Inbox Day ##############
###################################################

def load_email_ids(path):
    """
    Returns the ids of the emails in a JSON inbox file, in file order.

    Args:
        path (str): Path to the JSON file.

    Returns:
        email_ids (list): The email ids.
    """
    with open(path) as f:
        return [email["id"] for email in json.load(f)]


def run_inbox_day(agent, inbox, email_ids, query="Go through my unread inbox and handle each message."):
    """
    Places the day's emails in the inbox as unread and runs one agent on them.

    Args:
        agent (Agent): The agent to run.
        inbox (Inbox): The inbox the agent's tools act on.
        email_ids (list): The emails to place in the inbox.
        query (str): The request the agent receives. Defaults to the triage request.

    Returns:
        run (dict): The agent's answer, a snapshot of the inbox after the run,
            and the run's token and context trackers.
    """
    inbox.reset(email_ids)
    answer, tokens, context = agent.run(query)
    return {"answer": answer, "snapshot": inbox.snapshot(), "tokens": tokens, "context": context}

