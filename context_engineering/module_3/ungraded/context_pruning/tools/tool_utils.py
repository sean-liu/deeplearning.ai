from pydantic import BaseModel, Field, create_model


###################################################
################# REASONING CLASS #################
###################################################

class ToolReasoning(BaseModel):
    """
    Defines the structured sub-fields for the reasoning object.
    This will be nested under the 'reason' key in the final schema.

    Args:
        current_objective (str): The overarching goal the model is trying to achieve.
        why_selected_this_tool (str): The justification for choosing this specific tool.
        why_using_these_input_arguments (str): The rationale behind the specific argument values passed.
    """
    current_objective: str = Field(
        description=(
            "State your current overarching objective. "
            "Maximum 2 sentences."
        )
    )
    why_selected_this_tool: str = Field(
        description=(
            "Explain why you have selected this specific tool to "
            "advance the objective. Maximum 2 sentences."
        )
    )
    why_using_these_input_arguments: str = Field(
        description=(
            "Explain the rationale behind the specific values provided "
            "for the input arguments, including how prior outputs "
            "inform them. Maximum 2 sentences."
        )
    )


###################################################
################# BASE TOOL CLASS #################
###################################################

class Tool:
    """
    A base class that defines the shared architecture for any tool.
    """
    
    class ToolError(BaseModel):
        """
        Represents any error encountered during the execution of a tool.

        Args:
            message (str): A descriptive message detailing the specific error that occurred.
        """

        # Define a string attribute to hold the error message details
        message: str
        
    def __init__(self, name, description, input_model=None, output_model=None, include_reason=False, post_hooks=None):
        """
        Initializes the shared settings that every tool carries.

        Args:
            name (str): The unique tool name exposed to the model.
            description (str): A short description of what the tool does.
            input_model (type): The Pydantic model validating the tool's input. Defaults to None.
            output_model (type): The Pydantic model structuring the tool's output. Defaults to None.
            include_reason (bool): A flag to include reasoning in the input schema. Defaults to False.
            post_hooks (list): A list of hook functions to run after execution. Defaults to None.
        """
        # Store the unique name exposed to the model
        self.name = name
        # Store the human-readable description of the tool
        self.description = description
        # Store the model used to validate the input arguments
        self.input_model = input_model
        # Store the model used to structure the output data
        self.output_model = output_model
        # Assign the reasoning inclusion flag
        self.include_reason = include_reason
        # Store a list of hook functions to run after tool execution
        self.post_hooks = post_hooks or []
        
        # Resolve the parameters model once
        self.parameters_model = (
            self.merge_reasoning(input_model)
            if include_reason
            else input_model
        )

    def merge_reasoning(self, input_model):
        """
        Creates a new model that merges the input model with reasoning.

        Args:
            input_model (type): The original input Pydantic model, or None
                                when the tool defines no input model.

        Returns:
            reasoned_model (type): A new Pydantic model class combining the
                                   input model and reasoning fields, or the
                                   reasoning model alone when no input model
                                   was provided.
        """
        # Dynamically create the wrapper model holding the reasoning under a `reason` key
        ReasonWrapper = create_model(
            "ReasonWrapper",
            reason=(
                ToolReasoning, 
                Field(description="The structured rationale behind calling this tool and its arguments.")
            )
        )

        # Check whether the tool carries an input model to merge with
        if input_model is None:
            # Assign the reasoning model as the entire input schema
            reasoned_model = ReasonWrapper
            
            # Return the reasoning-only model
            return reasoned_model
        
        # Dynamically merge the input model with the wrapper, placing `reason` first
        reasoned_model = create_model(
            input_model.__name__,
            __base__=(input_model, ReasonWrapper),
        )
        # Return the newly created model
        return reasoned_model
    
    def run_post_hooks(self, args_model, output, **kwargs):
        """
        Iterates through and executes all registered post hooks.

        Args:
            args_model (object): The model containing arguments for execution.
            output (object): The tool output to transform.
            **kwargs (dict): Any additional context a hook needs beyond the
                             arguments and the output, forwarded to every hook.

        Returns:
            output (object): The output after all post hooks have been applied.
        """
        # Pass the output through each post hook in turn, chaining the result
        for hook in self.post_hooks:
            # Replace the output with this hook's transformed output
            output = hook(args_model, output, **kwargs)
        # Return the fully transformed output
        return output
    
    def to_json_schema(self):
        """
        Generates and returns the JSON schema representation of the tool.

        Returns:
            schema_dict (dict): A dictionary describing the JSON schema representation of the tool.
        """
        # Describe a tool that accepts no arguments when no model is available
        parameters_schema = (
            self.parameters_model.model_json_schema()
            if self.parameters_model is not None
            else {"type": "object", "properties": {}}
        )

        # Create a dictionary representing the tool's JSON schema
        schema_dict = {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": parameters_schema,
        }

        return schema_dict


###################################################
############### HYBRID SEARCH CORE ################
###################################################

def rrf(dense_results, sparse_results, rrf_k=60, dense_weight=1.0, sparse_weight=1.0):
    """
    Fuses a dense and a sparse ranking into one ranked list using Reciprocal Rank Fusion.

    Args:
        dense_results (dict): The dense leg's ids, documents and metadatas.
        sparse_results (dict): The sparse leg's ids, documents and metadatas.
        rrf_k (int): The fusion constant damping the influence of rank. Defaults to 60.
        dense_weight (float): The weight applied to the dense ranking. Defaults to 1.0.
        sparse_weight (float): The weight applied to the sparse ranking. Defaults to 1.0.

    Returns:
        ranked (list): The (doc_id, rrf_score) pairs sorted highest to lowest.
        doc_store (dict): The document text and metadata held against each identifier.
    """
    # Open the stores holding the fused scores and the retrieved documents
    rrf_scores = {}
    doc_store = {}

    # Award every hit a weighted score from its rank within its own leg
    for weight, results in ((dense_weight, dense_results), (sparse_weight, sparse_results)):
        for rank, (doc_id, document, metadata) in enumerate(zip(
            results["ids"], results["documents"], results["metadatas"]
        )):
            # Add this leg's contribution to any score the document already holds
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                weight / (rrf_k + rank + 1)
            )
            # Keep the document's text and metadata against its identifier
            doc_store[doc_id] = (document, metadata)

    # Rank every scored document highest to lowest
    ranked = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)

    # Return the ranking alongside the documents it refers to
    return ranked, doc_store
