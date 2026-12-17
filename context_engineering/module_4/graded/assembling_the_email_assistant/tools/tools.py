import math
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from . import tool_utils


###################################################
############## Fetch Unread Emails ################
###################################################

# How many characters of the body an email's snippet shows
SNIPPET_CHARS = 80


class EmailSummary(BaseModel):
    """
    One email as the inbox lists it, the way the Gmail API lists messages:
    its headers and a short snippet of the body.
    """
    id: str
    sender: str
    subject: str
    snippet: str


def snippet(body):
    """
    Returns the start of an email's body on one line, cut at a word boundary.

    Args:
        body (str): The email's body.

    Returns:
        snippet (str): Up to SNIPPET_CHARS characters, with "..." when the body is longer.
    """
    text = " ".join(body.split())
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."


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
    A tool that lists every unread email still in the inbox, without the bodies.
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
                "Lists every unread email in the inbox, each with an id, sender, subject, and a short "
                "snippet of the body. Call this first to see what needs handling, then call read_email "
                "for an email's full text."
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
                EmailSummary(id=e["id"], sender=e["from"], subject=e["subject"], snippet=snippet(e["body"]))
                for e in self.inbox.get_unread()
            ]
            return self.output_model(emails=emails)
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
#################### Read Email ###################
###################################################

class ReadEmailInput(BaseModel):
    """
    Input for the read email tool.
    """
    email_id: str = Field(description="The id of the email to read, as returned by fetch_unread_emails.")


class ReadEmailOutput(BaseModel):
    """
    One email, in full.
    """
    id: str
    sender: str
    subject: str
    body: str


class ReadEmailTool(tool_utils.Tool):
    """
    A tool that returns one email in full.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to read from.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="read_email",
            description=(
                "Returns one email in full (sender, subject, and body), by the id fetch_unread_emails "
                "returned. Read an email before you decide how to handle it."
            ),
            input_model=ReadEmailInput,
            output_model=ReadEmailOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            e = self.inbox.read(args.email_id)
            return self.output_model(id=e["id"], sender=e["from"], subject=e["subject"], body=e["body"])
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
            description="Stars an email to flag it as important to the user.",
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
            description="Marks an email as read once the user has seen it.",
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
            description="Archives an email, removing it from the inbox for good once the user is done with it.",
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



###################################################
################# Forward Email ###################
###################################################

class ForwardEmailInput(BaseModel):
    """
    Input for the forward email tool.
    """
    email_id: str = Field(description="The id of the email to forward, as returned by fetch_unread_emails.")
    to: str = Field(description="Who to forward the email to: a name or an email address.")
    note: str = Field(default="", description="An optional short note added above the forwarded email.")


class ForwardEmailOutput(BaseModel):
    """
    Confirmation that the email was forwarded.
    """
    message: str


class ForwardEmailTool(tool_utils.Tool):
    """
    A tool that forwards an email to another person.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="forward_email",
            description=(
                "Forwards an email to another person, such as a colleague or a teammate, "
                "with an optional note."
            ),
            input_model=ForwardEmailInput,
            output_model=ForwardEmailOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.forward(args.email_id, args.to, args.note))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################# Schedule Send ###################
###################################################

class ScheduleSendInput(BaseModel):
    """
    Input for the schedule send tool.
    """
    email_id: str = Field(description="The id of the email to reply to, as returned by fetch_unread_emails.")
    body: str = Field(description="The full text of the reply.")
    send_at: str = Field(description="When to send the reply, as a day and time, e.g. 'Tuesday 09:00'.")


class ScheduleSendOutput(BaseModel):
    """
    Confirmation that the reply was scheduled.
    """
    message: str


class ScheduleSendTool(tool_utils.Tool):
    """
    A tool that schedules a reply to an email, to be sent automatically later.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="schedule_send",
            description=(
                "Schedules a reply to an email so it is sent automatically at a set date and time. "
                "Unlike a draft, the reply goes out without further review."
            ),
            input_model=ScheduleSendInput,
            output_model=ScheduleSendOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.schedule_send(args.email_id, args.body, args.send_at))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################## Snooze Email ###################
###################################################

class SnoozeEmailInput(BaseModel):
    """
    Input for the snooze email tool.
    """
    email_id: str = Field(description="The id of the email to snooze, as returned by fetch_unread_emails.")
    until: str = Field(description="When the email should come back to the inbox, as a day and time, e.g. 'Monday 09:00'.")


class SnoozeEmailOutput(BaseModel):
    """
    Confirmation that the email was snoozed.
    """
    message: str


class SnoozeEmailTool(tool_utils.Tool):
    """
    A tool that snoozes an email: it leaves the inbox until a chosen time,
    then comes back as unread.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="snooze_email",
            description=(
                "Puts an email aside until a chosen day and time, then brings it back to the inbox as unread "
                "so the user is reminded about it. Use it to deal with an email later, not now."
            ),
            input_model=SnoozeEmailInput,
            output_model=SnoozeEmailOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.snooze(args.email_id, args.until))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################# Search Emails ###################
###################################################

class SearchEmailsInput(BaseModel):
    """
    Input for the search emails tool.
    """
    query: str = Field(description="A word or phrase to look for in the sender, subject, or body, e.g. 'Priya' or 'webhook'.")


class EmailMatch(BaseModel):
    """
    One email that matched a search.
    """
    id: str
    sender: str
    subject: str
    date: str


class SearchEmailsOutput(BaseModel):
    """
    The emails that matched, newest first.
    """
    matches: list[EmailMatch]


class SearchEmailsTool(tool_utils.Tool):
    """
    A tool that searches every email received so far, archived ones included.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to search.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="search_emails",
            description=(
                "Searches every email you have received, including older and archived ones, for a word or phrase "
                "in the sender, subject, or body. Lists the matches by id, sender, subject, and date."
            ),
            input_model=SearchEmailsInput,
            output_model=SearchEmailsOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            matches = [
                EmailMatch(id=e["id"], sender=e["from"], subject=e["subject"], date=e["date"])
                for e in self.inbox.search(args.query)
            ]
            return self.output_model(matches=matches)
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################## Report Spam ####################
###################################################

class ReportSpamInput(BaseModel):
    """
    Input for the report spam tool.
    """
    email_id: str = Field(description="The id of the email to report, as returned by fetch_unread_emails.")


class ReportSpamOutput(BaseModel):
    """
    Confirmation that the email was reported.
    """
    message: str


class ReportSpamTool(tool_utils.Tool):
    """
    A tool that reports an email as spam, moving it out of the inbox.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="report_spam",
            description="Reports an email as spam, such as an unwanted promotion or junk mail, and moves it out of the inbox.",
            input_model=ReportSpamInput,
            output_model=ReportSpamOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.report_spam(args.email_id))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################### Unsubscribe ###################
###################################################

class UnsubscribeInput(BaseModel):
    """
    Input for the unsubscribe tool.
    """
    email_id: str = Field(description="The id of an email from the mailing list, as returned by fetch_unread_emails.")


class UnsubscribeOutput(BaseModel):
    """
    Confirmation of the unsubscribe.
    """
    message: str


class UnsubscribeTool(tool_utils.Tool):
    """
    A tool that unsubscribes from the mailing list that sent an email.
    """

    def __init__(self, inbox, with_reasoning=False):
        """
        Args:
            inbox (Inbox): The simulated inbox to act on.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="unsubscribe",
            description=(
                "Unsubscribes from the mailing list that sent an email, so no more emails arrive from it. "
                "The email itself stays where it is."
            ),
            input_model=UnsubscribeInput,
            output_model=UnsubscribeOutput,
            include_reason=with_reasoning,
        )
        self.inbox = inbox

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(message=self.inbox.unsubscribe(args.email_id))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
############ Document Search (Module 2) ###########
###################################################

def format_chunks(documents, metadatas):
    """
    Formats document chunks for the agent, each headed by its file and section.

    Args:
        documents (list): The chunks' text.
        metadatas (list): The chunks' metadata, holding their path and section.

    Returns:
        results (str): The chunks, separated by a divider.
    """
    return "\n\n---\n\n".join(
        f"# File: {meta['path']} | Section: {meta['section']}\n{doc}"
        for doc, meta in zip(documents, metadatas)
    )


class SemanticSearchToolInput(BaseModel):
    """
    Defines the input schema for a semantic search.
    """
    query: str = Field(
        description=(
            "Natural language description of what you are looking for. Describe the "
            "topic or question, not exact wording, since matching is on meaning."
        )
    )
    n_results: int = Field(default=5, description="Number of results to return")


class SemanticSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a semantic search.
    """
    results: str


class SemanticSearchTool(tool_utils.Tool):
    """
    A tool that searches the user's work documents by meaning (from Module 2).
    """

    def __init__(self, collection, with_reasoning=False):
        """
        Args:
            collection (HybridCollection): The document collection to search.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="semantic_search",
            description=(
                "Searches the user's work documents, such as status reports, specifications, meeting notes, "
                "and postmortems, by conceptual similarity, and returns the matching sections. Use it when you "
                "know what the answer is about but not the exact words the documents use."
            ),
            input_model=SemanticSearchToolInput,
            output_model=SemanticSearchToolOutput,
            include_reason=with_reasoning,
        )
        self.collection = collection

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            results = self.collection.query(query_texts=[args.query], n_results=args.n_results)
            return self.output_model(results=format_chunks(results["documents"][0], results["metadatas"][0]))
        except Exception as e:
            return self.ToolError(message=str(e))


class RankedLexicalSearchToolInput(BaseModel):
    """
    Defines the input schema for a lexical keyword search.
    """
    query: str = Field(
        description=(
            "Keyword style query to score against the documents. Terms are matched individually, "
            "so extra keywords broaden the search instead of forming an exact phrase."
        )
    )
    n_results: int = Field(default=5, description="Maximum number of results to return")


class RankedLexicalSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a lexical search.
    """
    results: str


class RankedLexicalSearchTool(tool_utils.Tool):
    """
    A tool that scores a keyword query against the documents' BM25 sparse index (from Module 2).
    """

    def __init__(self, collection, with_reasoning=False):
        """
        Args:
            collection (HybridCollection): The document collection, paired with its sparse index.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        super().__init__(
            name="ranked_lexical_search",
            description=(
                "Searches the user's work documents for exact terms, names, or numbers using lexical ranking, "
                "and returns the matching sections. Use it when the question is anchored on a known keyword, "
                "such as an event name, a ticket id, or a date."
            ),
            input_model=RankedLexicalSearchToolInput,
            output_model=RankedLexicalSearchToolOutput,
            include_reason=with_reasoning,
        )
        self.collection = collection

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            sparse_results = self.collection.sparse_search(args.query, n_results=args.n_results)
            if not sparse_results["ids"]:
                return self.output_model(results=f"No results found for '{args.query}'.")
            return self.output_model(results=format_chunks(sparse_results["documents"], sparse_results["metadatas"]))
        except Exception as e:
            return self.ToolError(message=str(e))


class HybridSearchToolInput(BaseModel):
    """
    Defines the input schema for a hybrid search.
    """
    dense_query: str = Field(description="Natural language query for semantic matching.")
    sparse_query: str = Field(
        description=(
            "Keyword style query for exact names, numbers, or terms. Terms are matched individually, "
            "so extra keywords broaden the search instead of forming an exact phrase."
        )
    )
    dense_weight: float = Field(default=1.0, description="Weight for semantic matches. Raise it for conceptual questions.")
    sparse_weight: float = Field(
        default=1.0, description="Weight for exact keyword matches. Raise it when a term must appear verbatim."
    )
    n_results: int = Field(default=5, description="Number of combined results to retrieve.")
    n_candidates: int = Field(
        default=20,
        description="How many chunks each leg retrieves before fusion; values below n_results return fewer results.",
    )


class HybridSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a hybrid search.
    """
    results: str


class HybridSearchTool(tool_utils.Tool):
    """
    A tool that searches the documents by meaning and by keyword, fusing the
    two rankings with Reciprocal Rank Fusion (from Module 2).
    """

    def __init__(self, collection, embedding_function, with_reasoning=False, rrf_k=60):
        """
        Args:
            collection (HybridCollection): The document collection, paired with its sparse index.
            embedding_function (callable): The embedding function used to vectorize queries.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
            rrf_k (int): The Reciprocal Rank Fusion constant damping the influence of rank. Defaults to 60.
        """
        super().__init__(
            name="hybrid_search",
            description=(
                "Searches the user's work documents using both conceptual similarity and exact keyword matching, "
                "then merges the rankings and returns the matching sections. Use it when the question combines "
                "a topic with a concrete term, such as 'how retries work' and 'dead-letter'."
            ),
            input_model=HybridSearchToolInput,
            output_model=HybridSearchToolOutput,
            include_reason=with_reasoning,
        )
        self.collection = collection
        self.embedding_function = embedding_function
        self.rrf_k = rrf_k

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)

            # Dense leg: the chunks closest in meaning
            dense_response = self.collection.query(
                query_embeddings=self.embedding_function([args.dense_query]),
                n_results=args.n_candidates,
                include=["documents", "metadatas"],
            )
            dense_results = {key: dense_response[key][0] for key in ("ids", "documents", "metadatas")}

            # Sparse leg: the chunks that share the most keywords
            sparse_results = self.collection.sparse_search(args.sparse_query, n_results=args.n_candidates)

            # Fuse the two rankings into one
            ranked, chunk_store = tool_utils.rrf(
                dense_results, sparse_results,
                rrf_k=self.rrf_k, dense_weight=args.dense_weight, sparse_weight=args.sparse_weight,
            )
            if not ranked:
                return self.output_model(results="No results found.")

            top = [chunk_store[chunk_id] for chunk_id, _ in ranked[:args.n_results]]
            return self.output_model(results=format_chunks([doc for doc, _ in top], [meta for _, meta in top]))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################# Search Memory ###################
###################################################

# Weights of the four terms in the reranking score (from Lab 1)
RECENCY_WEIGHT = 1.0
REUSE_WEIGHT = 1.0
RELEVANCE_WEIGHT = 4.0
SOURCE_WEIGHT = 1.0

# How fast recency decays, per hour since last access
RECENCY_DECAY = 0.99

# How much each source is trusted
SOURCE_SCORES = {"user_direct": 1.0, "user_indirect": 0.6, "model": 0.3}


def score_memory(record, distance, now):
    """
    Scores a memory record by relevance, recency, reuse, and source, the
    reranking score from Lab 1.

    Args:
        record (MemoryRecord): The record to score.
        distance (float): The record's distance from the query, in the dense leg.
        now (datetime): The moment recency is measured from.

    Returns:
        score (float): The weighted sum of the four terms.
    """
    relevance = 1 - min(distance, 1.0)
    hours_since_access = (now - record.last_accessed).total_seconds() / 3600
    recency = RECENCY_DECAY ** hours_since_access
    reuse = 1 - math.exp(-record.access_count / 5)
    source = SOURCE_SCORES.get(record.source, 0.0)
    return (RECENCY_WEIGHT * recency
            + REUSE_WEIGHT * reuse
            + RELEVANCE_WEIGHT * relevance
            + SOURCE_WEIGHT * source)


class MemorySearchInput(BaseModel):
    """
    Input for the memory search tool.
    """
    query: str = Field(description="What to look up in long-term memory.")


class MemorySearchOutput(BaseModel):
    """
    The best matching memories, one per line.
    """
    results: str


class MemorySearchTool(tool_utils.Tool):
    """
    Exposes Memory.memory_search() to the LLM. With rerank on, a wider pool
    of candidates is scored by recency, reuse, relevance, and source, and the
    best matches are returned in score order instead of search order. Either
    way, records too far from the query are skipped.
    """

    def __init__(self, memory, rerank=False, n_results=1, pool_size=10, max_distance=None, now=None):
        """
        Args:
            memory (Memory): The long-term memory to search.
            rerank (bool): A flag to rerank a wider pool of candidates by score. Defaults to False.
            n_results (int): How many records to return. Defaults to 1.
            pool_size (int): How many candidates to score when reranking. Defaults to 10.
            max_distance (float): The largest distance from the query, in the dense leg, a record can
                have and still be returned. Defaults to None, which returns the best matches however far.
            now (datetime): The moment recency is measured from. Defaults to None, the current time.
        """
        super().__init__(
            name="search_memory",
            description="Searches long-term memory for facts about the user and rules for handling their email.",
            input_model=MemorySearchInput,
            output_model=MemorySearchOutput,
        )
        self.memory = memory
        self.rerank = rerank
        self.n_results = n_results
        self.pool_size = pool_size
        self.max_distance = max_distance
        self.now = now

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)

            if self.rerank:
                now = self.now or datetime.now(timezone.utc)
                candidates = self.memory.memory_search(args.query, n_results=self.pool_size)
                if self.max_distance is not None:
                    candidates = [(record, distance) for record, distance in candidates if distance <= self.max_distance]
                scored = [(record, score_memory(record, distance, now)) for record, distance in candidates]
                ranked = sorted(scored, key=lambda pair: pair[1], reverse=True)[:self.n_results]
                lines = [
                    f"{rank}. [{record.type}, {record.source}] {record.content} (score {score:.2f})"
                    for rank, (record, score) in enumerate(ranked, start=1)
                ]
            else:
                records = self.memory.memory_search(args.query, n_results=self.n_results + 4)
                if self.max_distance is not None:
                    records = [(record, distance) for record, distance in records if distance <= self.max_distance]
                records = records[:self.n_results]
                lines = [
                    f"{rank}. [{record.type}, {record.source}] {record.content} (distance {distance:.2f})"
                    for rank, (record, distance) in enumerate(records, start=1)
                ]

            return self.output_model(results="\n".join(lines) or "No memories found.")
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
#################### Ask User #####################
###################################################

class AskUserInput(BaseModel):
    """
    Input for the ask user tool.
    """
    question: str = Field(description="One specific question that the user's answer can settle.")


class AskUserOutput(BaseModel):
    """
    The user's answer.
    """
    answer: str


class AskUserTool(tool_utils.Tool):
    """
    Lets the LLM ask the user a question in the middle of a run, and hands
    it the user's answer.
    """

    def __init__(self, respond=input):
        """
        Args:
            respond (callable): Takes the question and returns the user's answer.
                Defaults to input(), which asks you in the notebook.
        """
        super().__init__(
            name="ask_user",
            description=(
                "Asks the user a question and returns their answer. Use it for decisions that depend "
                "on the user's preference, when neither the context nor memory settles them."
            ),
            input_model=AskUserInput,
            output_model=AskUserOutput,
        )
        self.respond = respond

    def __call__(self, model_args):
        try:
            args = self.input_model.model_validate_json(model_args)
            return self.output_model(answer=self.respond(args.question))
        except Exception as e:
            return self.ToolError(message=str(e))


###################################################
################### Tool Search ###################
###################################################

class ToolSearchInput(BaseModel):
    """
    Input schema for the tool_search tool.
    """
    query: str = Field(description=(
        "A short description of the action you need, e.g. 'read my unread "
        "emails' or 'archive an email'."
    ))


class ToolSearchOutput(BaseModel):
    """
    Output schema for the tool_search tool.
    """
    results: str
