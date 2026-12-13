from pydantic import BaseModel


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


    def __init__(self, name, description, input_model=None, output_model=None):
        """
        Initializes the shared settings that every tool carries.

        Args:
            name (str): The unique tool name exposed to the model.
            description (str): A short description of what the tool does.
            input_model (type): The Pydantic model validating the tool's input. Defaults to None.
            output_model (type): The Pydantic model structuring the tool's output. Defaults to None.
        """
        
        # Store the unique name exposed to the model
        self.name = name
        # Store the human-readable description of the tool
        self.description = description
        # Store the model used to validate the input arguments
        self.input_model = input_model
        # Store the model used to structure the output data
        self.output_model = output_model

    
    def to_json_schema(self):
        """
        Generates and returns the JSON schema representation of the tool.

        Returns:
            schema_dict (dict): A dictionary describing the JSON 
                                schema representation of the tool.
        """
        # Create a dictionary representing the tool's JSON schema
        schema_dict = {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.input_model.model_json_schema(),
        }

        return schema_dict