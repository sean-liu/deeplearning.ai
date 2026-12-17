from pydantic import BaseModel, Field

from . import tool_utils


###################################################
############## Fetch Unread Emails ################
###################################################

class EmailSummary(BaseModel):
    """
    One email as the agent sees it.
    """
    id: str
    sender: str
    subject: str
    body: str


class FetchUnreadEmailsInput(BaseModel):
    """
    The fetch tool takes no arguments.
    """


class FetchUnreadEmailsOutput(BaseModel):
    """
    The unread emails currently in the inbox.
    """
    emails: list[EmailSummary]


class FetchUnreadEmailsTool(tool_utils.Tool):
    """
    A tool that returns every unread email still in the inbox.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to read from.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="fetch_unread_emails",
            description=(
                "Returns every unread email in the inbox, each with an id, sender, "
                "subject, and body. Call this first to see what needs handling."
            ),
            input_model=FetchUnreadEmailsInput,
            output_model=FetchUnreadEmailsOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            self.input_model.model_validate_json(model_args or "{}")
            emails = [
                EmailSummary(id=e["id"], sender=e["from"], subject=e["subject"], body=e["body"])
                for e in self.inbox.get_unread()
            ]
            return self.output_model(emails=emails)
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################### Star Email ####################
###################################################

class StarEmailInput(BaseModel):
    """
    Input for the star email tool.
    """
    email_id: str = Field(description="The id of the email to star, as returned by fetch_unread_emails.")


class StarEmailOutput(BaseModel):
    """
    Confirmation that the email was starred.
    """
    message: str


class StarEmailTool(tool_utils.Tool):
    """
    A tool that stars an email.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="star_email",
            description="Stars an email so it stands out in the inbox.",
            input_model=StarEmailInput,
            output_model=StarEmailOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.star(args.email_id))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################## Mark As Read ###################
###################################################

class MarkAsReadInput(BaseModel):
    """
    Input for the mark as read tool.
    """
    email_id: str = Field(description="The id of the email to mark as read, as returned by fetch_unread_emails.")


class MarkAsReadOutput(BaseModel):
    """
    Confirmation that the email was marked as read.
    """
    message: str


class MarkAsReadTool(tool_utils.Tool):
    """
    A tool that marks an email as read.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="mark_as_read",
            description="Marks an email as read.",
            input_model=MarkAsReadInput,
            output_model=MarkAsReadOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.mark_read(args.email_id))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################# Archive Email ###################
###################################################

class ArchiveEmailInput(BaseModel):
    """
    Input for the archive email tool.
    """
    email_id: str = Field(description="The id of the email to archive, as returned by fetch_unread_emails.")


class ArchiveEmailOutput(BaseModel):
    """
    Confirmation that the email was archived.
    """
    message: str


class ArchiveEmailTool(tool_utils.Tool):
    """
    A tool that archives an email, removing it from the inbox.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="archive_email",
            description="Archives an email, removing it from the inbox.",
            input_model=ArchiveEmailInput,
            output_model=ArchiveEmailOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.archive(args.email_id))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################## Apply Label ####################
###################################################

class ApplyLabelInput(BaseModel):
    """
    Input for the apply label tool.
    """
    email_id: str = Field(description="The id of the email to label, as returned by fetch_unread_emails.")
    label: str = Field(description="The label to apply, e.g. 'Travel Expenses' or 'urgent'.")


class ApplyLabelOutput(BaseModel):
    """
    Confirmation that the label was applied.
    """
    message: str


class ApplyLabelTool(tool_utils.Tool):
    """
    A tool that applies a label to an email, e.g. 'Travel Expenses' or 'urgent'.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="apply_label",
            description="Applies a label to an email, e.g. 'Travel Expenses' or 'urgent'.",
            input_model=ApplyLabelInput,
            output_model=ApplyLabelOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.apply_label(args.email_id, args.label))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################## Draft Reply ####################
###################################################

class DraftReplyInput(BaseModel):
    """
    Input for the draft reply tool.
    """
    email_id: str = Field(description="The id of the email to reply to, as returned by fetch_unread_emails.")
    body: str = Field(description="The full text of the draft reply.")


class DraftReplyOutput(BaseModel):
    """
    Confirmation that the draft reply was saved.
    """
    message: str


class DraftReplyTool(tool_utils.Tool):
    """
    A tool that saves a draft reply to an email. Nothing is sent.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="draft_reply",
            description=(
                "Saves a draft reply to an email. Nothing is sent: the user reviews "
                "and sends drafts themselves."
            ),
            input_model=DraftReplyInput,
            output_model=DraftReplyOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.draft_reply(args.email_id, args.body))
        except Exception as e:
            return self.ToolError(message=str(e))
