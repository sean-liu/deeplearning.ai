import json
import re
import sqlite3

from pydantic import BaseModel, Field
from typing import Optional

from . import tool_utils
import helper_utils


###################################################
################# SEMANTIC SEARCH #################
###################################################

class SemanticSearchToolInput(BaseModel):
    """
    Defines the input schema for a semantic search.

    Args:
        query (str): The search phrase.
        n_results (int): Number of items to return.
    """
    query: str = Field(
        description=(
            "Natural language description of what you are looking for. Describe the "
            "behaviour or concept, not an identifier, since matching is on meaning."
        )
    )
    n_results: int = Field(default=5, description="Number of results to return")


class SemanticSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a semantic search.

    Args:
        results (str): The formatted string of found code snippets.
    """
    results: str


class SemanticSearchTool(tool_utils.Tool):
    """
    A tool designed to search the codebase using embedding similarity.
    """

    def __init__(self, collection, include_reason=False):
        """
        Initializes the semantic search tool.

        Args:
            collection: The database collection object.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name = "semantic_search",
            description = (
                "Search the platform’s indexed source code and documentation by conceptual similarity. "
                "Use this when exploring how a feature, behavior, or architectural concept is implemented and you do not know the exact identifiers or terminology used in the codebase. "
                "Semantic search returns relevant matches rather than all occurrences, so do not use it to prove that something is absent from the codebase."
            ),
            input_model = SemanticSearchToolInput,
            output_model = SemanticSearchToolOutput,
            include_reason = include_reason
        )

        # Store the collection instance for querying
        self.collection = collection

    def __call__(self, model_args):
        """
        Processes arguments, queries the database, and formats results.

        Args:
            model_args (str): A JSON formatted string containing the
                              search parameters.

        Returns:
            search_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and perform the search
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Query the collection using the natural language input
            results = self.collection.query(
                query_texts=[args.query],
                n_results=args.n_results
            )

            # Format each result with file path and line number for context
            formatted = []
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                formatted.append(f"# File: {meta['path']} | Line: {meta['start_line']}\n{doc}")

            # Construct the structured output containing the search results
            search_output = SemanticSearchToolOutput(results="\n\n".join(formatted))

            # Return the successfully populated output instance
            return search_output

        # Catch exceptions arising from parsing or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error


###################################################
############## SYMBOL LEXICAL SEARCH ##############
###################################################

class SymbolLexicalSearchToolInput(BaseModel):
    """
    Defines the input schema for an exact symbol lookup.

    Args:
        symbol_name (str): The exact name of the function or class to find.
    """
    symbol_name: str = Field(
        description=(
            "The exact, case-sensitive name of the function or class, without parentheses "
            "or a module prefix. For example EscalationRepository or requires_immediate_attention."
        )
    )


class SymbolLexicalSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a symbol lexical search.

    Args:
        results (str): The JSON-formatted string of found definitions.
    """
    results: str


class SymbolLexicalSearchTool(tool_utils.Tool):
    """
    A tool designed to find exact definitions by matching against stored symbol metadata.
    """

    def __init__(self, collection, include_reason=False):
        """
        Initializes the symbol lexical search tool.

        Args:
            collection: The database collection to query.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name = "symbol_lexical_search",
            description = (
                "Search the platform’s indexed source code for an exact function or class name in symbol metadata. "
                "Use this when you already know the symbol name and need the canonical definition site, rather than a broader list of mentions or call sites. "
                "This tool is for exact lookup, so a near miss will not return a suggested match."
            ),
            input_model = SymbolLexicalSearchToolInput,
            output_model = SymbolLexicalSearchToolOutput,
            include_reason = include_reason
        )

        # Store the collection instance for querying
        self.collection = collection

    def __call__(self, model_args):
        """
        Processes arguments, queries the database, and returns results.

        Args:
            model_args (str): A JSON formatted string containing the
                              symbol lexical search arguments.

        Returns:
            symbol_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and perform the search
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Filter the collection by the exact symbol name in metadata
            results = self.collection.get(where={"symbol": args.symbol_name})

            # Report a clear message when no matching definition is stored
            if not results["documents"]:
                result_str = f"Symbol '{args.symbol_name}' not found."
            else:
                result_str = json.dumps(results["documents"], indent=2)

            # Construct the structured output
            symbol_output = SymbolLexicalSearchToolOutput(results=result_str)

            # Return the successfully populated output instance
            return symbol_output

        # Catch exceptions arising from parsing or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error


###################################################
############# PATTERN LEXICAL SEARCH ##############
###################################################

class PatternLexicalSearchToolInput(BaseModel):
    """
    Defines the input schema for a regex pattern search.

    Args:
        pattern (str): The regex pattern to search for.
        path_filter (str, optional): Restrict search to a specific file path.
        n_results (int): Maximum number of matches to return.
    """
    pattern: str = Field(
        description=(
            "Regular expression matched against chunk text, for example "
            "'_escalate_\\w+' or 'def .*notification'. Use it when the shape of the text "
            "matters; for a plain literal term, ranked_lexical_search ranks results better."
        )
    )
    path_filter: Optional[str] = Field(
        None,
        description=(
            "Narrow the search to one file, given as the path exactly as it appears in "
            "results, such as feedback_app/app/services/escalation_policy.py."
        )
    )
    n_results: int = Field(
        default=5,
        description=(
            "Maximum number of matches to return. Matches are unranked, so raise it "
            "when a broad pattern needs a fuller picture."
        )
    )


class PatternLexicalSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a pattern lexical search.

    Args:
        results (str): The JSON-formatted string of found matches.
    """
    results: str


class PatternLexicalSearchTool(tool_utils.Tool):
    """
    A tool designed to search the codebase using regex pattern matching.
    """

    def __init__(self, collection, include_reason=False):
        """
        Initializes the pattern lexical search tool.

        Args:
            collection: The database collection object.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name = "pattern_lexical_search",
            description = (
                "Search the platform’s indexed source code by regex over chunk text to find structural patterns. "
                "Use this when the question depends on naming conventions, decorators, imports, or repeated code shapes rather than broader meaning. "
                "This tool is best for precise text patterns; it is not a semantic search and should not be used when the question is about overall behavior."
            ),
            input_model = PatternLexicalSearchToolInput,
            output_model = PatternLexicalSearchToolOutput,
            include_reason = include_reason
        )

        # Store the collection instance for querying
        self.collection = collection

    def __call__(self, model_args):
        """
        Processes arguments, queries the database, and returns results.

        Args:
            model_args (str): A JSON formatted string containing the
                              regex pattern and optional filter.

        Returns:
            regex_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and perform the search
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Build an optional metadata filter for file path
            where_clause = {"path": args.path_filter} if args.path_filter else None

            # Match the regex pattern against chunk content
            results = self.collection.get(
                where_document={"$regex": args.pattern},
                where=where_clause,
                limit=args.n_results,
            )

            # Construct the structured output
            regex_output = PatternLexicalSearchToolOutput(results=json.dumps(results["documents"], indent=2))

            # Return the successfully populated output instance
            return regex_output

        # Catch exceptions arising from parsing or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error


###################################################
################# LEXICAL SEARCH ##################
###################################################

class RankedLexicalSearchToolInput(BaseModel):
    """
    Defines the input schema for a lexical keyword search.

    Args:
        query (str): The keyword style query to score against the codebase.
        n_results (int): Maximum number of results to return.
    """
    query: str = Field(
        description=(
            "Keyword style query to score against the codebase. Terms are "
            "matched individually, so extra keywords broaden the search "
            "instead of forming an exact phrase. Identifiers are matched "
            "whole, so write NOTIFICATION_MIN_URGENCY rather than notification."
        )
    )
    n_results: int = Field(default=5, description="Maximum number of results to return")


class RankedLexicalSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a lexical search.

    Args:
        results (str): The formatted string of found code chunks.
    """
    results: str


class RankedLexicalSearchTool(tool_utils.Tool):
    """
    A tool that scores an exact keyword query against the codebase's BM25 sparse index.
    """

    def __init__(self, collection, include_reason=False):
        """
        Initializes the lexical search tool.

        Args:
            collection: The database collection, paired with its sparse index, to search against.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name = "ranked_lexical_search",
            description = (
                "Search the platform’s indexed source code and documentation for exact terms, identifiers, or literals using lexical ranking. "
                "Use this when the question is anchored on a known keyword, error message, or symbol name and you want the most relevant occurrences across the codebase. "
                "This is a literal-term search, so it is best for exact matches rather than conceptual understanding."
            ),
            input_model = RankedLexicalSearchToolInput,
            output_model = RankedLexicalSearchToolOutput,
            include_reason = include_reason
        )

        # Store the collection instance for querying
        self.collection = collection

    def __call__(self, model_args):
        """
        Processes arguments, scores the query against the sparse index, and formats results.

        Args:
            model_args (str): A JSON formatted string containing the
                              search parameters.

        Returns:
            search_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and perform the search
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Score the keywords against the collection's sparse index for a ranked match list
            sparse_results = self.collection.sparse_search(
                args.query, n_results=args.n_results
            )

            # Report a clear message when no chunk carries any query term
            if not sparse_results["ids"]:
                search_output = RankedLexicalSearchToolOutput(
                    results=f"No results found for '{args.query}'."
                )
                return search_output

            # Format each result with file path and line number for context
            formatted = [
                f"# File: {meta['path']} | Line: {meta['start_line']}\n{doc}"
                for doc, meta in zip(
                    sparse_results["documents"], sparse_results["metadatas"]
                )
            ]

            # Construct the structured output containing the search results
            search_output = RankedLexicalSearchToolOutput(results="\n\n---\n\n".join(formatted))

            # Return the successfully populated output instance
            return search_output

        # Catch exceptions arising from parsing or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error


###################################################
################## HYBRID SEARCH ##################
###################################################

class HybridSearchToolInput(BaseModel):
    """
    Defines the input schema for a hybrid search.

    Args:
        dense_query (str): The natural language query for semantic matching.
        sparse_query (str): The keyword style query for exact names or terms.
        dense_weight (float): The weight controlling the influence of semantic matches.
        sparse_weight (float): The weight controlling the influence of keyword matches.
        n_results (int): The number of combined results to retrieve.
        n_candidates (int): The number of candidates each leg retrieves before fusion.
    """

    # Define the natural language query the dense leg matches on meaning
    dense_query: str = Field(
        description="Natural language query for semantic matching."
    )

    # Define the keyword query the sparse leg scores term by term
    sparse_query: str = Field(
        description=(
            "Keyword style query for exact identifiers, error messages or "
            "literal strings. Terms are matched individually, so extra "
            "keywords broaden the search instead of forming an exact phrase. "
            "Identifiers are matched whole, so write "
            "NOTIFICATION_MIN_URGENCY rather than notification."
        )
    )

    # Define the weight applied to the dense ranking during fusion
    dense_weight: float = Field(
        default=1.0,
        description=(
            "Weight for semantic matches. Raise it for conceptual questions. "
            "Raising it far above sparse_weight stops keyword matches "
            "influencing the ranking at all."
        )
    )

    # Define the weight applied to the sparse ranking during fusion
    sparse_weight: float = Field(
        default=1.0,
        description=(
            "Weight for exact keyword matches. Raise it when the query "
            "centres on an identifier that must appear verbatim."
        )
    )

    # Define how many fused results the search returns
    n_results: int = Field(
        default=5,
        description="Number of combined results to retrieve."
    )

    # Define how deep each leg searches before the two rankings are fused
    n_candidates: int = Field(
        default=20,
        description=(
            "How many chunks each leg retrieves before fusion. Costs "
            "nothing to raise and gives the fusion more to work with; "
            "values below n_results return fewer results."
        )
    )


class HybridSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a hybrid search.

    Args:
        results (str): The formatted string of fused code chunks, ranked by RRF score.
    """
    results: str


class HybridSearchTool(tool_utils.Tool):
    """
    A tool that searches the collection twice over, once by meaning and once by
    keyword, fusing the two rankings into one ranked list of code chunks.
    """

    def __init__(self, collection, local_ef, include_reason=False, rrf_k=60):
        """
        Initializes the hybrid search tool.

        Args:
            collection: The database collection, paired with its sparse index, to search against.
            local_ef (callable): The embedding function used to vectorize queries.
            include_reason (bool): A flag to include reasoning in the input schema.
            rrf_k (int): The Reciprocal Rank Fusion constant damping the influence of rank. Defaults to 60.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name = "hybrid_search",
            description = (
                "Search the platform’s indexed source code using both conceptual similarity and exact keyword matching, then merge the rankings. "
                "Use this when the question combines a description of behavior or decision logic with a concrete rule, threshold, condition, or literal term that should be part of the answer. "
                "This is the single-call tool for mixed concept-plus-rule queries where both meaning and exact wording matter."
            ),
            input_model = HybridSearchToolInput,
            output_model = HybridSearchToolOutput,
            include_reason = include_reason
        )

        # Store the collection this tool searches for chunks
        self.collection = collection

        # Store the embedding function that vectorizes the dense query
        self.local_ef = local_ef

        # Store the fusion constant that damps the influence of rank
        self.rrf_k = rrf_k

    def __call__(self, model_args):
        """
        Validates the provided arguments and returns the fused search results.

        Args:
            model_args (str): A JSON formatted string containing the
                              hybrid search parameters.

        Returns:
            search_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and run both retrieval legs
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Convert the natural language query into a numerical vector representation
            query_vector = self.local_ef([args.dense_query])

            # Use the numerical vector to find the most semantically related chunks in the database
            dense_response = self.collection.query(
                query_embeddings=query_vector,
                n_results=args.n_candidates,
                include=["documents", "metadatas"],
            )

            # Flatten the response, which nests one list of results per query
            dense_results = {
                "ids": dense_response["ids"][0],
                "documents": dense_response["documents"][0],
                "metadatas": dense_response["metadatas"][0],
            }

            # Score the keywords against the collection's sparse index for a ranked match list
            sparse_results = self.collection.sparse_search(
                args.sparse_query, n_results=args.n_candidates
            )

            # Fuse the two rankings into one
            ranked, chunk_store = tool_utils.rrf(
                dense_results, sparse_results,
                rrf_k=self.rrf_k,
                dense_weight=args.dense_weight,
                sparse_weight=args.sparse_weight,
            )

            # Report a clear message when neither leg matched anything
            if not ranked:
                return HybridSearchToolOutput(results="No results found.")

            # Format each of the top chunks with its file path and line number for context
            formatted = []
            for chunk_id, _ in ranked[:args.n_results]:
                # Read the stored text and metadata for this chunk
                chunk, metadata = chunk_store[chunk_id]

                # Attach the source location the agent needs to follow up
                formatted.append(
                    f"# File: {metadata['path']} | Line: {metadata['start_line']}\n{chunk}"
                )

            # Construct the structured output containing the search results
            search_output = HybridSearchToolOutput(results="\n\n---\n\n".join(formatted))

            ########### TOOL EXECUTION END ###########

            # Return the successfully populated output instance
            return search_output

        # Catch exceptions arising from parsing, vectorization, or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error

###################################################
################# DATABASE QUERY ##################
###################################################

class DatabaseQueryToolInput(BaseModel):
    """
    Defines the input schema for a read-only database query.

    Args:
        sql (str): A single read-only SQL SELECT statement.
    """
    sql: str = Field(description="A single read-only SQL SELECT statement to run against the application's SQLite database")


class DatabaseQueryToolOutput(BaseModel):
    """
    Defines the output schema resulting from a database query.

    Args:
        results (str): The formatted string of returned rows.
    """
    results: str


class DatabaseQueryTool(tool_utils.Tool):
    """
    A tool for querying the application's live data with read-only SQL.
    """

    def __init__(self, db_path, include_reason=False):
        """
        Initializes the database query tool.

        Args:
            db_path (str): Path to the SQLite database file, opened read-only.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name="database_query",
            description=(
                "Query the application’s SQLite database directly using read-only SQL. "
                "Use this when the question is about live records, counts, statuses, customer names, escalations, or notifications rather than code behavior or implementation details. "
                "This tool answers questions about actual data, not what the codebase appears to say."
            ),
            input_model=DatabaseQueryToolInput,
            output_model=DatabaseQueryToolOutput,
            include_reason=include_reason,
        )

        # Open the database in read-only mode via a URI connection string
        self.db_uri = f"file:{db_path}?mode=ro"

    def __call__(self, model_args):
        """
        Processes arguments, runs the SQL query, and formats the rows returned.

        Args:
            model_args (str): A JSON formatted string containing the SQL statement.

        Returns:
            query_output (object): Structured query results or a tool error.
        """
        # Attempt to validate arguments and perform the query
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Connect read-only and run the statement, capping at 50 rows
            conn = sqlite3.connect(self.db_uri, uri=True)
            try:
                cursor = conn.execute(args.sql)
                columns = [d[0] for d in cursor.description] if cursor.description else []
                rows = cursor.fetchmany(50)
            finally:
                conn.close()

            # Report a clear message when the query returns nothing
            if not rows:
                return DatabaseQueryToolOutput(results="Query returned no rows.")

            # Format the header row followed by each result row
            lines = [" | ".join(columns)]
            lines += [" | ".join(str(v) for v in row) for row in rows]

            # Construct the structured output
            query_output = DatabaseQueryToolOutput(results="\n".join(lines))

            # Return the successfully populated output instance
            return query_output

        # Catch exceptions arising from parsing or database errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=f"Database query failed: {e}")
            # Return the structured error model to the caller
            return tool_error


###################################################
################### LOG SEARCH ####################
###################################################

class LogSearchToolInput(BaseModel):
    """
    Defines the input schema for a log search.

    Args:
        pattern (str): Regex pattern to match against log lines.
        n_results (int): Maximum number of matching lines to return.
    """
    pattern: str = Field(description="Regex pattern to match against log lines (e.g. 'suppressed' or 'escalat\\w+')")
    n_results: int = Field(default=5, description="Maximum number of matching lines to return")


class LogSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a log search.

    Args:
        results (str): The formatted string of matching log lines.
    """
    results: str


class LogSearchTool(tool_utils.Tool):
    """
    A tool designed to search the application's runtime log file using regex matching.
    """

    def __init__(self, log_path, include_reason=False):
        """
        Initializes the log search tool.

        Args:
            log_path (str): Path to the application's plain-text log file.
            include_reason (bool): A flag to include reasoning in the input schema.
        """
        # Initialize the parent class with this tool's identity, schemas, and reasoning configuration
        super().__init__(
            name="log_search",
            description=(
                "Search the application’s runtime log file for matching events and messages. "
                "Use this when the question is about what actually happened during execution, including escalations, notifications, suppressed actions, or other operational events. "
                "This tool answers runtime questions that the codebase alone cannot tell you, so use it to confirm behavior rather than infer it."
            ),
            input_model=LogSearchToolInput,
            output_model=LogSearchToolOutput,
            include_reason=include_reason,
        )

        # Store the path to the log file for repeated queries
        self.log_path = log_path

    def __call__(self, model_args):
        """
        Processes arguments, scans the log file, and formats matching lines.

        Args:
            model_args (str): A JSON formatted string containing the
                              search parameters.

        Returns:
            search_output (object): Structured search results or a tool error.
        """
        # Attempt to validate arguments and perform the search
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            # Compile the pattern once for repeated matching against each line
            regex = re.compile(args.pattern)

            # Read every line, keeping its 1-based position for reference
            with open(self.log_path, "r") as f:
                lines = f.readlines()

            # Collect every line whose text matches the pattern
            matches = [
                (lineno, line.rstrip("\n"))
                for lineno, line in enumerate(lines, start=1)
                if regex.search(line)
            ]

            # Report a clear message when no line matches
            if not matches:
                return LogSearchToolOutput(results=f"No log lines matched pattern '{args.pattern}'.")

            # Keep the most recent matches: log lines are chronological, so the
            # tail of the file holds the most recent activity
            top = matches[-args.n_results:][::-1]

            # Format each result with its line number for reference
            formatted = [f"# Line {lineno}\n{line}" for lineno, line in top]

            # Construct the structured output containing the search results
            search_output = LogSearchToolOutput(results="\n\n".join(formatted))

            # Return the successfully populated output instance
            return search_output

        # Catch exceptions arising from parsing, regex compilation, or file errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error

class ToolSearchInput(BaseModel):
    """Input schema for the tool_search tool."""
    query: str = Field(description=(
        "A short description of the capability you need, e.g. 'search the "
        "codebase by meaning' or 'search the runtime logs'."
    ))


class ToolSearchOutput(BaseModel):
    """Output schema for the tool_search tool."""
    results: str
