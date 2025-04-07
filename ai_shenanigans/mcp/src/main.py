"""MCP Server for retrieving documentation for Python libraries."""

import asyncio
import logging
import os

from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP

from .config import CACHE_DIR, DOCS_URLS
from .handlers.doc_handler import DocHandler
from .utils.doc_utils import check_cache, save_to_cache

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Ensure cache directory exists
os.makedirs(CACHE_DIR, exist_ok=True)


class DocumentationMCPServer:
    """MCP Server for retrieving documentation for Python libraries."""

    def __init__(self) -> None:
        """Initialize the Documentation MCP Server with handlers and tools."""
        # Create the MCP server with a descriptive name
        self.mcp: FastMCP = FastMCP("documentation_server")
        self.doc_handler: DocHandler = DocHandler(DOCS_URLS)
        logger.info(
            f"Documentation MCP Server initialized with libraries: {list(DOCS_URLS.keys())}"
        )
        self._setup_tools()

    def _setup_tools(self) -> None:
        """Register MCP tools for documentation retrieval."""

        @self.mcp.tool()
        async def get_docs(query: str, library: str) -> str:
            """Retrieve documentation for a specific topic in a library.

            Args:
                query: Search term or topic
                library: The library to search in (langchain, langgraph, pydantic)

            Returns:
                Documentation content as a string
            """
            return await self._get_docs(query, library)

        @self.mcp.tool()
        async def get_multiple_docs(queries: list[dict[str, str]]) -> dict[str, str]:
            """Retrieve documentation for multiple topics in parallel.

            Args:
                queries: List of query objects, each with 'query' and 'library' fields

            Returns:
                Dictionary mapping query identifiers to documentation content
            """
            return await self._get_multiple_docs(queries)

        @self.mcp.tool()
        async def list_supported_libraries() -> dict[str, list[str] | dict[str, str]]:
            """List all supported libraries and their documentation URLs."""
            libraries = list(DOCS_URLS.keys())
            return {
                "supported_libraries": libraries,
                "documentation_urls": DOCS_URLS,
            }

    async def _get_multiple_docs(self, queries: list[dict[str, str]]) -> dict[str, str]:
        """Internal method to handle multiple documentation retrievals in parallel.

        Args:
            queries: List of query objects, each with 'query' and 'library' fields

        Returns:
            Dictionary mapping query identifiers to documentation content
        """
        if not queries:
            return {"error": "No queries provided"}

        # Create tasks for all queries
        tasks = []
        for i, query_obj in enumerate(queries):
            query = query_obj.get("query", "")
            library = query_obj.get("library", "")

            # Skip invalid queries
            if not query or not library:
                continue

            # Create identifier for this query
            query_id = f"{i}_{library}_{query}"

            # Create task
            task = asyncio.create_task(self._get_docs(query, library))
            tasks.append((query_id, task))

        # If no valid queries were found
        if not tasks:
            return {"error": "No valid queries provided"}

        # Wait for all tasks to complete
        results = {}
        for query_id, task in tasks:
            try:
                result = await task
                results[query_id] = result
            except Exception as e:
                logger.error(f"Error processing query {query_id}: {str(e)}")
                results[query_id] = f"Error: {str(e)}"

        return results

    async def _get_docs(self, query: str, library: str) -> str:
        """Internal method to handle documentation retrieval.

        Args:
            query: The search query
            library: The library name to search in

        Returns:
            Documentation content as a string
        """
        if not query or not library:
            return "Both query and library are required"

        if library not in DOCS_URLS:
            available_libs = list(DOCS_URLS.keys())
            return f"Library '{library}' not supported. Available libraries: {available_libs}"

        # Check cache first
        has_cache, cached_content = check_cache(query, library, CACHE_DIR)
        if has_cache and cached_content:
            logger.info(f"Using cached documentation for '{query}' in {library}")
            return cached_content

        logger.info(f"Retrieving documentation for '{query}' in {library}")

        # Search for documentation
        search_results = await self.doc_handler.search_documentation(query, library)

        if not search_results:
            return f"No documentation found for '{query}' in {library}"

        # Extract content from search results
        content = await self.doc_handler.extract_content(search_results, library)

        # Add metadata to the content
        content = f"Documentation for '{query}' in {library}\n\n{content}"

        # Cache the results
        save_to_cache(content, query, library, CACHE_DIR)

        return content

    def run(self) -> None:
        """Run the MCP server."""
        # Use run() with stdio transport explicitly for VS Code integration
        self.mcp.run(transport="stdio")


def main() -> None:
    """Run the MCP server."""
    logger.info("Starting Documentation MCP Server...")
    server = DocumentationMCPServer()
    server.run()  # Call run directly instead of using asyncio
    logger.info("Server stopped")


if __name__ == "__main__":
    main()
