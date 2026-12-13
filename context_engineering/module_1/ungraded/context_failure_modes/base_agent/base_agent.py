import json
import torch

from . import console_output


def get_llm_response(system_prompt, user_prompt, model, tokenizer, temperature=0.1, seed=42):
    """
    Generates a text response based on the provided prompts and model
    configuration.

    Args:
        system_prompt (str): The instructional text for the system.
        user_prompt (str): The input query provided for generation.
        model (object): The loaded language model instance.
        tokenizer (object): The tokenizer for the language model.
        temperature (float): The sampling temperature for generation.
        seed (int): The seed value for random number generation.

    Returns:
        decoded_output (str): The successfully generated text response.
        error_msg (str): The formatted message if an error occurs.
    """
    try:
        # Format the system and user prompts into a structured message list
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Apply the model chat template to the structured messages
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Tokenize the formatted text and prepare tensors
        model_inputs = tokenizer([text], return_tensors="pt").to("cpu")

        # Set the seed before generation to ensure reproducibility
        torch.manual_seed(seed)

        # Generate the response sequence using the language model
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=250,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id
        )

        # Isolate only the newly generated token IDs from the output
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                model_inputs.input_ids, generated_ids
            )
        ]

        # Decode the token IDs into a human readable string format
        decoded_output = tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

        # Return the final decoded string
        return decoded_output

    except Exception as e:
        # Create a formatted error message string
        error_msg = f"An error occurred: {str(e)}"

        # Return the error message
        return error_msg



class Agent:
    """
    An agent that answers in a single pass, making one tool call to gather
    context and then generating its response from what came back. It runs
    no tool calling loop and never revisits the knowledge base.
    """

    def __init__(self, system_prompt, model, tokenizer, tools, n_results=7):
        """
        Initializes the agent with the necessary models and tool.

        Args:
            system_prompt (str): The instructions defining the behavior.
            model (object): The language model instance.
            tokenizer (object): The tokenizer for the model.
            tools (list): A list holding the search tool the agent calls.
            n_results (int): The number of documents to retrieve.
        """
        # Store the system prompt defining the behavior
        self.system_prompt = system_prompt

        # Store the loaded language model
        self.model = model

        # Store the tokenizer for the model
        self.tokenizer = tokenizer

        # Initialize the tool placeholder
        self.search_tool = None

        # Iterate through the provided tools to assign the specific tool needed
        for tool in tools:
            if tool.__class__.__name__ == "SearchTool":
                self.search_tool = tool

        # Store the number of documents to retrieve
        self.n_results = n_results


    def run(self, query):
        """
        Makes a single tool call to retrieve context, then generates the
        response from whatever that one call returned.

        Args:
            query (str): The user query to be answered.

        Returns:
            response (str): The generated text response.
        """

        # Display system and user prompts
        console_output.out.print_system_message(self.system_prompt)
        console_output.out.print_user_message(query)
        
        # Prepare the search arguments dictionary
        search_args = {"query": query, "n_results": self.n_results}

        # Display the search tool input
        console_output.out.print_tool_input(
            self.search_tool.name, search_args
        )

        # Execute the search tool with JSON-serialized arguments to retrieve content
        search_result = self.search_tool(json.dumps(search_args))

        # Guard against a tool error before using the structured result
        if isinstance(search_result, self.search_tool.ToolError):
            # Display the structured error reported by the tool
            console_output.out.print_tool_error(search_result.message)
            # Return the error message rather than proceeding without content
            return f"An error occurred while running {self.search_tool.name}: {search_result.message}"

        # Display the output of the search tool
        console_output.out.print_tool_output(
            self.search_tool.name, search_result
        )

        # Join the retrieved documents with a separator
        context_text = "\n\n---\n\n".join(search_result.documents)

        # Build the augmented system prompt with the context
        system_with_context = (
            f"{self.system_prompt}\n\n"
            f"Context Files:\n\n{context_text}"
        )

        # Generate the response based on context using the configured model
        response = get_llm_response(
            system_prompt=system_with_context,
            user_prompt=query,
            model=self.model,
            tokenizer=self.tokenizer,
        )

        # Print the generated response
        console_output.out.print_agent_response(response)

        # Return the generated response
        return response
