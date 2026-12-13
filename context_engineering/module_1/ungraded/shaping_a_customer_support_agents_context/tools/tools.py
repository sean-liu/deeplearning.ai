import json
import os
from typing import Optional

from pydantic import BaseModel, Field

from . import tool_utils

###################################################
############## Search Policies Tool ###############
###################################################

############## Structured Tool Input ##############
class SearchPoliciesInput(BaseModel):
    """
    Defines the input schema for a policy search.

    Args:
        policy_names (list): The policy file names to retrieve.
    """

    # Define the policy file names this search retrieves
    policy_names: list[str] = Field(
        default=[
            "policy_already_refunded.txt",
            "policy_event_date_restriction.txt",
            "policy_refund.txt",
            "policy_refund_processing_time.txt"
        ],
        description=("The policy file names to retrieve.")
    )


######## Structured Single Document Format ########
class PolicyDocument(BaseModel):
    """
    Defines a single policy document returned by a search.

    Args:
        path (str): The document path, relative to the policies directory.
        effective_date (str): The date the document came into effect.
        content (str): The full text of the policy document.
    """

    # Define the path identifying the policy
    path: str

    # Define the date the document came into effect, read from its header
    effective_date: str

    # Define the full policy text the agent reasons over
    content: str


############# Structured Tool Output ##############
class SearchPoliciesOutput(BaseModel):
    """
    Defines the output schema resulting from a policy search.

    Args:
        found (int): The count of policy documents returned.
        policies (list): The policy documents matching the search.
        message (str): A short summary of the search outcome.
    """

    # Define the count of policy documents returned
    found: int

    # Define the policy documents matching the search
    policies: list[PolicyDocument]

    # Define a short summary of the search outcome
    message: str


############## Search Policies Tool ###############
class SearchPoliciesTool(tool_utils.Tool):
    """
    A tool that retrieves the refund policies the agent must apply, returning
    every copy of each requested name found anywhere in the policies directory.
    """

    def __init__(self, policies_dir, with_reasoning=False, post_hooks=None):
        """
        Initializes the policy tool with the directory it searches.

        Args:
            policies_dir (str): The directory holding the policy documents.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
            post_hooks (list): A list of hook functions to run after execution. Defaults to None.
        """
        # Initialize the parent class with this tool's identity, schemas, reasoning configuration and hooks
        super().__init__(
            name = "search_policies",
            description = (
                "Retrieve the refund policies. Call this before deciding whether "
                "an order can be refunded."
            ),
            input_model = SearchPoliciesInput,
            output_model = SearchPoliciesOutput,
            include_reason = with_reasoning,
            post_hooks = post_hooks
        )

        # Store the directory this tool searches for policy documents
        self.policies_dir = policies_dir


    def __call__(self, model_args):
        """
        Validates the provided arguments and returns the matching policies.

        Args:
            model_args (str): A JSON formatted string containing the
                              search arguments.

        Returns:
            policies_output (object): An instance holding the policy documents.
            tool_error (object): An error model instance if validation or
                                 execution fails.
        """
        # Attempt to validate arguments and read the policy documents
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Report a missing directory rather than returning an empty set silently
            if not os.path.isdir(self.policies_dir):
                return SearchPoliciesOutput(
                    found=0,
                    policies=[],
                    message=f"No policy directory exists at '{self.policies_dir}'."
                )

            # Collect every copy of the requested policies held anywhere in the tree
            file_paths = []
            for current_dir, _, file_names in os.walk(self.policies_dir):
                for file_name in file_names:
                    # Keep only the policies this search asked for
                    if file_name in args.policy_names:
                        # Record the path relative to the policies directory
                        file_paths.append(
                            os.path.relpath(
                                os.path.join(current_dir, file_name), self.policies_dir
                            )
                        )

            # Read every matching file into a structured document
            documents = []
            for file_path in sorted(file_paths):
                # Open the policy file in read mode with UTF-8 encoding
                with open(os.path.join(self.policies_dir, file_path), "r", encoding="utf-8") as f:
                    # Read the whole document, header included
                    policy_text = f.read().strip()

                # Split the header line away from the rest of the document (EFFECTIVE DATE)
                header_line, _, policy_body = policy_text.partition("\n")

                # Reject a document that does not follow the dated header template
                if not header_line.startswith("EFFECTIVE DATE:"):
                    raise ValueError(
                        f"Policy '{file_path}' does not open with an EFFECTIVE DATE line."
                    )

                # Lift the date out of the header, leaving the body as the content
                effective_date = header_line.replace("EFFECTIVE DATE:", "").strip()

                # Store the path and date alongside the policy body
                documents.append(
                    PolicyDocument(
                        path=file_path,
                        effective_date=effective_date,
                        content=policy_body.strip()
                    )
                )

            # Summarize what the search returned
            if documents:
                message = f"Returned {len(documents)} policy document(s)."
            else:
                message = f"None of the requested policies exist in '{self.policies_dir}'."

            # Construct the structured output holding the policy documents
            policies_output = SearchPoliciesOutput(
                found=len(documents),
                policies=documents,
                message=message,
            )

            ########### TOOL EXECUTION END ###########

            # [POST HOOK]: Check if any post hooks are attached
            if self.post_hooks:
                # Run the post-hooks over the output before it is returned
                policies_output = self.run_post_hooks(args, policies_output)

            # Return the successfully populated output instance
            return policies_output

        # Catch exceptions arising from parsing or file reading errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error



###################################################
################### Order Schema ##################
###################################################

class Order(BaseModel):
    """
    Defines a single customer order held in the orders database.

    Args:
        order_id (str): The unique identifier of the order.
        username (str): The account name that placed the order.
        total_tickets (int): The quantity of tickets purchased.
        order_date (str): The date the order was placed.
        event_date (str): The date the event takes place.
        refund_status (bool): Whether a refund has been processed.
        refund_date (str): The date of the refund, or None if unrefunded.
    """

    # Define the unique identifier of the order
    order_id: str
    # Define the account name that placed the order
    username: str
    # Define the quantity of tickets purchased
    total_tickets: int
    # Define the date the order was placed
    order_date: str
    # Define the date the event takes place
    event_date: str
    # Define whether a refund has already been processed
    refund_status: bool
    # Define the date of the refund, left empty while unrefunded
    refund_date: Optional[str]



###################################################
################ Order Lookup Tool ################
###################################################

############## Structured Tool Input ##############
class OrderLookupInput(BaseModel):
    """
    Defines the input schema for an order lookup.

    Args:
        order_id (str): The order ID stated by the customer, if any.
        username (str): The username stated by the customer, if any.
    """

    # Define the order ID taken from the customer's request
    order_id: Optional[str] = Field(
        default=None,
        description="The order ID stated by the customer, if they gave one"
    )

    # Define the username taken from the customer's request
    username: Optional[str] = Field(
        default=None,
        description="The username stated by the customer, if they gave one"
    )


############# Structured Tool Output ##############
class OrderLookupOutput(BaseModel):
    """
    Defines the output schema resulting from an order lookup.

    Args:
        found (bool): Whether a matching order was located.
        message (str): A short summary of the lookup outcome.
        order (object): The matching order, or None when nothing was found.
    """

    # Define whether a matching order was located
    found: bool

    # Define a short summary of the lookup outcome
    message: str

    # Define the matching order, left empty when nothing was found
    order: Optional[Order] = None


################ Order Lookup Tool ################
class OrderLookupTool(tool_utils.Tool):
    """
    A tool that fetches a single customer order from the orders database,
    matching on the order ID, the username, or both when both are given.
    """

    def __init__(self, orders_path, with_reasoning=False):
        """
        Initializes the lookup tool with the orders database it reads.

        Args:
            orders_path (str): The file path of the orders database.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        # Initialize the parent class with this tool's identity, schemas and reasoning configuration
        super().__init__(
            name = "order_lookup",
            description = (
                "Fetch a customer's order details using either the order ID or "
                "the username taken from their request. Supply whichever the "
                "customer gave. Call this before considering any refund"
            ),
            input_model = OrderLookupInput,
            output_model = OrderLookupOutput,
            include_reason = with_reasoning
        )

        # Store the path of the orders database this tool reads
        self.orders_path = orders_path


    def __call__(self, model_args):
        """
        Validates the provided arguments and fetches the matching order.

        Args:
            model_args (str): A JSON formatted string containing the
                              lookup arguments.

        Returns:
            lookup_output (object): An instance holding the matching order.
            tool_error (object): An error model instance if validation or
                                 execution fails.
        """
        # Attempt to validate arguments and read the orders database
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Ask for an identifier when the customer supplied neither
            if not args.order_id and not args.username:
                return OrderLookupOutput(
                    found=False,
                    message=(
                        "An order ID or a username is needed to look up an "
                        "order. Ask the customer for one."
                    )
                )

            # Open the orders database in read mode with UTF-8 encoding
            with open(self.orders_path, "r", encoding="utf-8") as f:
                # Parse the whole orders database into a list of records
                orders = json.load(f)

            # Match on every identifier supplied, so two identifiers must agree
            record = next(
                (
                    order for order in orders
                    if (args.order_id is None or order["order_id"] == args.order_id)
                    and (args.username is None or order["username"] == args.username)
                ),
                None
            )

            # Report the missing record rather than inventing one
            if record is None:
                # Flag the conflict when the customer supplied two identifiers
                if args.order_id and args.username:
                    message = (
                        f"No order matches both order ID '{args.order_id}' and "
                        f"username '{args.username}'. Ask the customer which is correct."
                    )
                # Name the single identifier that matched nothing
                else:
                    message = f"No order exists for '{args.order_id or args.username}'."

                return OrderLookupOutput(found=False, message=message)

            # Construct the structured output holding the matched order
            lookup_output = OrderLookupOutput(
                found=True,
                message=f"Order {record['order_id']} found.",
                order=Order(**record)
            )

            ########### TOOL EXECUTION END ###########

            # Return the successfully populated output instance
            return lookup_output

        # Catch exceptions arising from parsing or file reading errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error



###################################################
################ Refund Order Tool ################
###################################################

############## Structured Tool Input ##############
class RefundOrderInput(BaseModel):
    """
    Defines the input schema for a refund.

    Args:
        order_id (str): The identifier of the order to refund.
    """

    # Define the identifier of the order being refunded
    order_id: str = Field(description="The ID of the order to refund")


############# Structured Tool Output ##############
class RefundOrderOutput(BaseModel):
    """
    Defines the output schema resulting from a refund.

    Args:
        success (bool): Whether the refund was applied.
        message (str): A short summary of the refund outcome.
        order (object): The order after the attempt, or None if not found.
    """

    # Define whether the refund was applied
    success: bool

    # Define a short summary of the refund outcome
    message: str

    # Define the order as it stands after the attempt
    order: Optional[Order] = None


################ Refund Order Tool ################
class RefundOrderTool(tool_utils.Tool):
    """
    A tool that refunds an order and writes the change back to the orders
    database.
    """

    def __init__(self, orders_path, current_date, with_reasoning=False):
        """
        Initializes the refund tool with the database and the current date.

        Args:
            orders_path (str): The file path of the orders database.
            current_date (str): The date stamped onto processed orders.
            with_reasoning (bool): A flag to include reasoning in the input schema. Defaults to False.
        """
        # Initialize the parent class with this tool's identity, schemas and reasoning configuration
        super().__init__(
            name = "refund_order",
            description = (
                "Refund an order once the policies allow it. This is "
                "final and cannot be repeated. Only call this after "
                "checking the policies"
            ),
            input_model = RefundOrderInput,
            output_model = RefundOrderOutput,
            include_reason = with_reasoning
        )

        # Store the path of the orders database this tool updates
        self.orders_path = orders_path

        # Store the date stamped onto orders this tool processes
        self.current_date = current_date


    def __call__(self, model_args):
        """
        Validates the provided arguments and refunds the requested order.

        Args:
            model_args (str): A JSON formatted string containing the
                              refund arguments.

        Returns:
            refund_output (object): An instance holding the refund outcome.
            tool_error (object): An error model instance if validation or
                                 execution fails.
        """
        # Attempt to validate arguments and update the orders database
        try:
            # Parse and validate the incoming JSON string into the input model
            args = self.input_model.model_validate_json(model_args)

            ########## TOOL EXECUTION START ##########

            # Open the orders database in read mode with UTF-8 encoding
            with open(self.orders_path, "r", encoding="utf-8") as f:
                # Parse the whole orders database into a list of records
                orders = json.load(f)

            # Locate the order the agent asked to refund
            record = next(
                (order for order in orders if order["order_id"] == args.order_id),
                None
            )

            # Report the missing record rather than inventing one
            if record is None:
                return RefundOrderOutput(
                    success=False,
                    message=f"No order exists for '{args.order_id}'."
                )

            # Refuse a repeat refund, as the action is final
            if record["refund_status"]:
                return RefundOrderOutput(
                    success=False,
                    message=(
                        f"Order {args.order_id} was already refunded on "
                        f"{record['refund_date']} and cannot be refunded again."
                    ),
                    order=Order(**record)
                )

            # Record the refund, update status and add date of refund
            record["refund_status"] = True
            record["refund_date"] = self.current_date

            # Write the updated database back, keeping one order per line
            with open(self.orders_path, "w", encoding="utf-8") as f:
                # Render each order on its own line to keep the file searchable
                lines = ",\n".join(f"  {json.dumps(order)}" for order in orders)
                # Wrap the rendered orders in the surrounding JSON array
                f.write(f"[\n{lines}\n]")

            # Construct the structured output holding the refunded order
            refund_output = RefundOrderOutput(
                success=True,
                message=f"Order {args.order_id} refunded on {self.current_date}.",
                order=Order(**record)
            )

            ########### TOOL EXECUTION END ###########

            # Return the successfully populated output instance
            return refund_output

        # Catch exceptions arising from parsing or file access errors
        except Exception as e:
            # Wrap the caught exception message into the structured error model
            tool_error = self.ToolError(message=str(e))
            # Return the structured error model to the caller
            return tool_error