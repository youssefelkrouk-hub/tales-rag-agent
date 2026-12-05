from fastmcp import FastMCP

mcp = FastMCP()

@mcp.tool()
def get_stories():
    """List all story titles available in the collection.

        Returns:
            A list of story titles users can choose from when asking about a story.
    """

    return [
        "The Library of Unfinished Things",
        "The 11:52 to Halvorden",
        "The Skerry Blue",
        "Lantern Bread"
    ]


if __name__ == "__main__":
    mcp.run(transport="streamable-http",port=8080)
