import json

from pydantic import BaseModel, ConfigDict, Field

from . import tool_utils


###################################################
############### Hybrid Search Tool ################
###################################################

############## Structured Tool Input ##############
class HybridSearchToolInput(BaseModel):
    """
    Defines the input schema for a hybrid search.

    Args:
        dense_query (str): The natural language query for semantic matching.
        sparse_query (str): The keyword style query for exact names, dates, or terms.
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
            "Keyword style query for exact names, dates, titles or "
            "literal terms. Terms are matched individually, so extra "
            "keywords broaden the search instead of forming an exact "
            "phrase."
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
            "centres on a name or date that must appear verbatim."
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
            "How many documents each leg retrieves before fusion. Costs "
            "nothing to raise and gives the fusion more to work with; "
            "values below n_results return fewer results."
        )
    )



######## Structured Single Document Format ########
class HybridSearchToolResult(BaseModel):
    """
    Defines a single document returned by a hybrid search.

    Args:
        doc_id (str): The unique identifier of the retrieved document.
        rrf_score (float): The Reciprocal Rank Fusion score for the document.
        content (str): The text of the retrieved document.
    """

    # Define the identifier the document is stored under
    doc_id: str = Field(
        description="The unique identifier of the retrieved document."
    )

    # Define the fused score that ranked this document
    rrf_score: float = Field(
        description="The Reciprocal Rank Fusion (RRF) score for the document."
    )

    # Define the document text the agent reasons over
    content: str = Field(
        description="The text of the retrieved document."
    )



############# Structured Tool Output ##############
class HybridSearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a hybrid search.

    Args:
        documents_found (int): The number of documents the search returned.
        results (list): The retrieved documents, each with its identifier,
            fusion score and text.
    """

    # Define how many documents the search returns
    documents_found: int = Field(
        description=(
            "How many results are returned below. A count under the "
            "number requested, zero included, is a genuine search result "
            "and not an error. Repeating the same query will not return "
            "more, so vary the query to reach different results."
        )
    )

    # Define the retrieved documents the search returns
    results: list[HybridSearchToolResult] = Field(
        description=(
            "One entry per retrieved document, each with its doc_id, RRF "
            "score and text."
        )
    )



############### Hybrid Search Tool ################
class HybridSearchTool(tool_utils.Tool):
    """
    A tool that searches the collection twice over, once by meaning and once by
    keyword, fusing the two rankings into one ranked list of documents.
    """

    def __init__(self, collection, local_ef, with_reasoning=False, rrf_k=60):
        """
        Initializes the search tool with the collection it searches.

        Args:
            collection (object): The database collection, paired with its sparse index, to search against.
            local_ef (callable): The embedding function used to vectorize queries.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
            rrf_k (int): The Reciprocal Rank Fusion constant damping the influence of rank. Defaults to 60.
        """
        # Initialize the parent class with this tool's identity, schemas and reasoning configuration
        super().__init__(
            name = "hybrid_search",
            description = (
                "Search the knowledge base using both conceptual similarity and exact keyword matching, then merge the rankings. "
                "Use this when the question combines a description of a person, work, or event with a concrete name, date, title, or literal term that should be part of the answer. "
                "This is the single-call tool for mixed description-plus-detail queries where both meaning and exact wording matter."
            ),
            input_model = HybridSearchToolInput,
            output_model = HybridSearchToolOutput,
            include_reason = with_reasoning,
        )

        # Store the collection this tool searches for documents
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
                              search arguments.

        Returns:
            search_output (object): An instance holding the retrieved documents.
            tool_error (object): An error model instance if validation or
                                 execution fails.
        """
        # Attempt to validate arguments and run both retrieval legs
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Convert the natural language query into a numerical vector representation
            query_vector = self.local_ef([args.dense_query])

            # Use the numerical vector to find the most semantically related docs in the database
            dense_response = self.collection.query(
                query_embeddings=query_vector,
                n_results=args.n_candidates,
                include=["documents", "metadatas"]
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
            ranked, doc_store = tool_utils.rrf(
                dense_results, sparse_results,
                rrf_k=self.rrf_k,
                dense_weight=args.dense_weight,
                sparse_weight=args.sparse_weight,
            )

            # Open the list holding one structured entry per returned document
            results = []

            # Build one entry per doc, carrying each document's full text
            for doc_id, rrf_score in ranked[:args.n_results]:
                # Read the stored text for this document
                document, _ = doc_store[doc_id]

                # Append one structured entry per retrieved document
                results.append(
                    HybridSearchToolResult(
                        doc_id=doc_id,
                        rrf_score=round(rrf_score, 3),
                        content=document,
                    )
                )

            # Construct the structured output, counting the documents it returns
            search_output = self.output_model(
                documents_found=len(results), results=results
            )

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
############## Read Scratchpad Tool ###############
###################################################

############## Structured Tool Input ##############
class ReadScratchpadToolInput(BaseModel):
    """
    Defines the input schema for reading a saved tool call back from the scratchpad.

    Args:
        path (str): The path of the saved tool call to read.
    """

    # Define the path of the saved tool call to read
    path: str = Field(
        description="The path of one saved tool call, exactly as the list gives it."
    )



############# Structured Tool Output ##############
class ReadScratchpadToolOutput(BaseModel):
    """
    Defines the output schema resulting from reading a saved tool call back, holding
    every field the tool call returned beside its path and objective.

    Args:
        path (str): The path the tool call was read from.
        current_objective (str): What the tool call was made for.
    """

    # Keep every field the saved tool call returned, whichever tool made it
    model_config = ConfigDict(extra="allow")

    # Define the path the tool call was read from
    path: str = Field(
        description="The path this tool call was read from."
    )

    # Define what the tool call was made for
    current_objective: str = Field(
        description=(
            "What the tool call was made for, in the words used when it was made."
        )
    )



############## Read Scratchpad Tool ###############
class ReadScratchpadTool(tool_utils.Tool):
    """
    A tool that reads one saved tool call back from the scratchpad, in full.
    """

    def __init__(self, scratchpad):
        """
        Initializes the read tool with the scratchpad it reads from.

        Args:
            scratchpad (object): The scratchpad holding the saved tool calls and their paths.
        """
        # Initialize the parent class with this tool's identity and schemas
        super().__init__(
            name = "read_scratchpad",
            description = (
                "Read one saved tool call back in full, as it was returned before a compaction took it out of the window. "
                "Use this only when you need the complete tool call and the compaction does not carry enough of it. "
                "Pass a path from the list of saved tool calls. "
                "It reads back only what a tool already returned, never anything new."
            ),
            input_model = ReadScratchpadToolInput,
            output_model = ReadScratchpadToolOutput,
        )

        # Store the scratchpad this tool reads saved tool calls from
        self.scratchpad = scratchpad


    def __call__(self, model_args):
        """
        Validates the provided arguments and returns the saved tool call.

        Args:
            model_args (str): A JSON formatted string containing the
                              path of the saved tool call.

        Returns:
            read_output (object): An instance holding the saved tool call.
            tool_error (object): An error model instance if validation or
                                 reading fails.
        """
        # Attempt to validate arguments and read the saved tool call
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Refuse any path the scratchpad did not write itself
            if args.path not in {entry["path"] for entry in self.scratchpad.entries}:
                raise ValueError(
                    f"{args.path} is not a saved tool call. Use a path from the list."
                )

            # Load the saved tool call from its file
            with open(args.path, encoding="utf-8") as saved_file:
                saved_call = json.load(saved_file)

            # Construct the structured output, naming the path it was read from
            read_output = self.output_model(path=args.path, **saved_call)

            ########### TOOL EXECUTION END ###########

            # Return the successfully populated output instance
            return read_output

        # Catch exceptions arising from parsing, or from a path that was never saved
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error
