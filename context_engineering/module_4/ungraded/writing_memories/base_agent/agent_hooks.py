def load_agents_md_hook(path="Agents.md"):
    """
    Reads the curated, static guide file and returns it as a message for the
    agent to place right after its system prompt. Attached as an on_run_start
    hook, it runs once before every run.

    Args:
        path (str): Path to the guide file. Defaults to "Agents.md".

    Returns:
        messages (list): A single system message holding the guide.
    """
    # Read the whole guide file
    with open(path) as f:
        guide = f.read().strip()

    # Return the guide as a message of its own
    return [{"role": "system", "content": guide}]
