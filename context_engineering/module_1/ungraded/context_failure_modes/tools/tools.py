import os

from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers.utils.logging import disable_progress_bar, enable_progress_bar

from . import tool_utils

###################################################
################### Search Tool ###################
###################################################

############## Structured Tool Input ##############
class SearchToolInput(BaseModel):
    """
    Defines the input schema for a semantic search tool execution.

    Args:
        query (str): The natural language search query.
        n_results (int): The number of results to return.
    """

    # Define a string field representing the natural language query
    query: str = Field(description="Natural language search query")

    # Define an integer field for the number of results to return
    n_results: int = Field(default=5, description="Number of results")


############# Structured Tool Output ##############
class SearchToolOutput(BaseModel):
    """
    Defines the output schema resulting from a semantic search tool
    execution.

    Args:
        documents (list[str]): The text content of the matched documents.
    """

    # Define a list field to capture the matched document texts
    documents: list[str]


################### Search Tool ###################
class SearchTool(tool_utils.Tool):
    """
    A tool that searches knowledge base documents by semantic meaning,
    reading them straight from the documents directory. Returns the raw
    text content of the matched documents for the language model to
    derive its answer from.
    """

    def __init__(self, documents_dir, embedding_model_dir="./.embedding_model/all-MiniLM-L6-v2"):
        """
        Initializes the search tool with the directory it searches.

        Args:
            documents_dir (str): The directory holding the knowledge base documents.
            embedding_model_dir (str): The directory holding the local embedding model.
        """
        # Initialize the parent class with this tool's identity and schemas
        super().__init__(
            name = "search_documents",
            description = "Search NovaCloud knowledge base documents by meaning",
            input_model = SearchToolInput,
            output_model = SearchToolOutput
        )

        # Store the directory this tool searches for documents
        self.documents_dir = documents_dir

        # Hold back the loading bar transformers draws while weights are read
        disable_progress_bar()

        # Load the embedding model that measures each document against the query
        try:
            self.embedding_model = SentenceTransformer(embedding_model_dir)
        # Restore the bar so later model loads still report their progress
        finally:
            enable_progress_bar()


    def __call__(self, model_args):
        """
        Validates the provided arguments and returns the matching documents.

        Args:
            model_args (str): A JSON formatted string containing the
                              search arguments.

        Returns:
            search_output (object): An instance holding the matched documents.
            tool_error (object): An error model instance if validation or
                                 execution fails.
        """
        # Attempt to validate arguments and read the knowledge base documents
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Report a missing directory rather than returning an empty set silently
            if not os.path.isdir(self.documents_dir):
                return SearchToolOutput(documents=[])

            # Collect every document held in the directory
            file_names = sorted(
                f for f in os.listdir(self.documents_dir) if f.endswith(".txt")
            )

            # Read every document into memory, keeping its file name alongside it
            contents = []
            for file_name in file_names:
                # Open the document in read mode with UTF-8 encoding
                with open(os.path.join(self.documents_dir, file_name), "r", encoding="utf-8") as f:
                    # Read the whole document, exactly as it sits on disk
                    contents.append(f.read())

            # Embed the query and every document into the same vector space
            query_vector = self.embedding_model.encode([args.query])[0]
            document_vectors = self.embedding_model.encode(contents)

            # Measure how far each document sits from the query in that space
            distances = ((document_vectors - query_vector) ** 2).sum(axis=1)

            # Order the documents by meaning, closest to the query first
            ranked = sorted(range(len(contents)), key=lambda i: distances[i])

            # Keep the closest documents, labelling each with the file it came from
            documents = [
                f"[FILE: {file_names[i]}]\n{contents[i]}"
                for i in ranked[:args.n_results]
            ]

            # Construct the structured output holding the matched documents
            search_output = SearchToolOutput(documents=documents)

            ########### TOOL EXECUTION END ###########

            # Return the successfully populated output instance
            return search_output

        # Catch exceptions arising from parsing or file reading errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error
