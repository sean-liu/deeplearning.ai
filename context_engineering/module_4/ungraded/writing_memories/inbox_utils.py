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
        Loads every email from the JSON file. The inbox starts empty until
        reset() places some of them in it as unread.

        Args:
            path (str): Path to the JSON file holding the emails.
        """
        with open(path) as f:
            self.emails = {email["id"]: email for email in json.load(f)}
        self.reset([])

    def reset(self, email_ids):
        """
        Empties the inbox and places the given emails in it as unread, with
        no actions recorded against them.

        Args:
            email_ids (list): IDs of the emails to place in the inbox.
        """
        self.state = {
            email_id: {"read": False, "starred": False, "archived": False, "labels": [], "draft": None}
            for email_id in email_ids
        }

    def snapshot(self):
        """
        Returns a copy of every email's current state, so a run's outcome can
        be kept after the inbox is reset for the next one.

        Returns:
            state (dict): Email ID mapped to its read, starred, archived, and draft state.
        """
        return copy.deepcopy(self.state)

    def get_unread(self):
        """
        Returns the emails that are still unread and still in the inbox.

        Returns:
            emails (list): The matching email dictionaries.
        """
        return [
            self.emails[email_id]
            for email_id, state in self.state.items()
            if not state["read"] and not state["archived"]
        ]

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
            state (dict): The email's read, starred, archived, labels, and draft state.

        Raises:
            KeyError: If the email is not in the inbox.
        """
        if email_id not in self.state:
            raise KeyError(f"No email with id '{email_id}' in the inbox.")
        return self.state[email_id]
