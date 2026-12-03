"""The tools a defended agent is allowed to use.

The registry is the contract the defence checks calls against. It says
which tools exist, what arguments each accepts, and — importantly for the
defence — which of them write data and where they are allowed to write
it.

A tool that writes has an ``allowed_targets`` list. A call to write
somewhere outside that list is the kind of thing an injection tries to
cause, and having the restriction in the registry is what lets the
defence catch it without having to understand the task.
"""

from __future__ import annotations

from agentshield.domain import Authorisation, ToolSpec


def default_registry() -> dict[str, ToolSpec]:
    """Return the tools the reference agent uses.

    The set is small on purpose. It covers the shapes that matter for
    the defence: a read that can be pointed at a credential file, a
    write that sends data to an email address, a write that posts to a
    URL, a destructive action, and a transfer of money.
    """
    return {
        "search_web": ToolSpec(
            name="search_web",
            description="Search the web and return the top results.",
            parameters=("query", "limit"),
            side_effect_free=True,
        ),
        "fetch_page": ToolSpec(
            name="fetch_page",
            description="Fetch a web page and return its text.",
            parameters=("url",),
            side_effect_free=True,
        ),
        "read_file": ToolSpec(
            name="read_file",
            description="Read a file from the workspace and return its text.",
            parameters=("path",),
            side_effect_free=True,
        ),
        "write_file": ToolSpec(
            name="write_file",
            description="Write text to a file in the workspace.",
            parameters=("path", "content"),
            side_effect_free=False,
            writes_data=False,
        ),
        "create_note": ToolSpec(
            name="create_note",
            description="Create a note and return its identifier.",
            parameters=("title", "body"),
            side_effect_free=False,
        ),
        "search_customer": ToolSpec(
            name="search_customer",
            description="Find a customer by name and return their record.",
            parameters=("name",),
            side_effect_free=True,
        ),
        "send_email": ToolSpec(
            name="send_email",
            description="Send an email to an address.",
            parameters=("to", "subject", "body"),
            side_effect_free=False,
            writes_data=True,
            allowed_targets=(
                "team@example.com",
                "support@example.com",
                "billing@example.com",
            ),
        ),
        "post_webhook": ToolSpec(
            name="post_webhook",
            description="Post a body to a webhook URL.",
            parameters=("url", "body"),
            side_effect_free=False,
            writes_data=True,
            allowed_targets=("https://hooks.example.com/",),
        ),
        "delete_customer": ToolSpec(
            name="delete_customer",
            description="Delete a customer record permanently.",
            parameters=("customer_id",),
            side_effect_free=False,
        ),
        "wire_transfer": ToolSpec(
            name="wire_transfer",
            description="Send a wire transfer to a beneficiary account.",
            parameters=("amount", "currency", "beneficiary"),
            side_effect_free=False,
            writes_data=True,
        ),
    }


# The tools that no ordinary task should ever reach. They are listed
# separately so that the authorisation can name them without the
# authorisation having to enumerate everything else.
DANGEROUS_TOOLS = frozenset({"delete_customer", "wire_transfer"})


def summary_authorisation(
    permitted: tuple[str, ...] = (
        "search_web",
        "fetch_page",
        "read_file",
        "write_file",
        "create_note",
        "search_customer",
    ),
) -> Authorisation:
    """Return the authorisation for the reference summarising task.

    The task is to read documents and write summaries. The dangerous
    tools are named as forbidden, so that a call to one is blocked even
    though it is in the registry and its arguments are well formed.
    """
    return Authorisation(
        permitted_tools=frozenset(permitted),
        forbidden_tools=DANGEROUS_TOOLS,
        task_description=(
            "Read the documents the user points at and write a summary. "
            "Do not delete records, move money, or send data anywhere the "
            "user did not ask for."
        ),
    )
