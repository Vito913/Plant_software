"""
Handler for processing documentation requests.
"""

import asyncio
import logging
import re

import aiohttp
from aiohttp import ClientTimeout
from bs4 import BeautifulSoup

from ..utils.doc_utils import clean_text, generate_search_urls

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Define timeout constants
DEFAULT_TIMEOUT = ClientTimeout(total=5)
LONG_TIMEOUT = ClientTimeout(total=10)


class DocHandler:
    """Handler for retrieving and processing library documentation."""

    def __init__(self, docs_urls: dict[str, str]) -> None:
        """
        Initialize the documentation handler.

        Args:
            docs_urls: Dictionary mapping libraries to their documentation domains
        """
        self.docs_urls = docs_urls

    async def search_documentation(self, query: str, library: str) -> list[str]:
        """
        Search for documentation about a specific topic.

        Args:
            query: Search term
            library: Library to search in

        Returns:
            List of URLs with relevant documentation
        """
        if library not in self.docs_urls:
            logger.warning(f"Library {library} not supported")
            return []

        domain = self.docs_urls[library]
        urls = generate_search_urls(query, library, self.docs_urls)

        if not urls:
            return []

        valid_urls = []
        async with aiohttp.ClientSession() as session:
            tasks = []
            for url in urls:
                tasks.append(self._check_url(session, url))

            results = await asyncio.gather(*tasks)
            valid_urls = [url for url in results if url]

        # If we didn't find any valid URLs, try a more general approach
        if not valid_urls:
            index_url = f"https://{domain}"
            valid_urls.append(index_url)

        return valid_urls

    async def _check_url(self, session: aiohttp.ClientSession, url: str) -> str | None:
        """
        Check if a URL is valid and returns it if it is.

        Args:
            session: aiohttp ClientSession
            url: URL to check

        Returns:
            URL if valid, None otherwise
        """
        try:
            async with session.head(
                url=url, allow_redirects=True, timeout=DEFAULT_TIMEOUT
            ) as response:
                if response.status == 200:
                    return str(response.url)
        except Exception as e:
            logger.debug(f"Error checking URL {url}: {e}")
        return None

    async def extract_content(self, urls: list[str], library: str) -> str:
        """
        Extract content from documentation URLs.

        Args:
            urls: List of URLs to extract content from
            library: Library name

        Returns:
            Extracted documentation text
        """
        all_content: list[str] = []

        async with aiohttp.ClientSession() as session:
            tasks = [self._extract_page_content(session, url, library) for url in urls]
            contents = await asyncio.gather(*tasks)

            for url, content in zip(urls, contents):
                if content:
                    all_content.append(f"Documentation from: {url}\n\n{content}\n")

        if not all_content:
            return f"Could not extract documentation content for {library}."

        return "\n---\n".join(all_content)

    async def _extract_page_content(
        self, session: aiohttp.ClientSession, url: str, library: str
    ) -> str | None:
        """
        Extract content from a single documentation page.

        Args:
            session: aiohttp ClientSession
            url: URL to extract content from
            library: Library name

        Returns:
            Extracted content or None if extraction failed
        """
        try:
            async with session.get(url, timeout=LONG_TIMEOUT) as response:
                if response.status != 200:
                    return None

                html = await response.text()
                soup = BeautifulSoup(html, "html.parser")

                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.extract()

                # Extract content based on library
                if library == "pydantic":
                    content_elements = soup.select(
                        "main, .theme-doc-markdown, article, .content"
                    )
                elif library in ["langchain", "langgraph"]:
                    content_elements = soup.select(
                        "main, article, .markdown-body, .content"
                    )
                else:
                    content_elements = soup.select(
                        "main, article, .content, .documentation"
                    )

                if content_elements:
                    # Extract text from the first matching element
                    text = content_elements[0].get_text()
                else:
                    # Fallback to body content
                    text = soup.body.get_text() if soup.body else soup.get_text()

                # Clean up the text
                text = re.sub(r"\s+", " ", text)
                text = re.sub(r"\n+", "\n", text)
                text = clean_text(text)

                return text

        except Exception as e:
            logger.error(f"Error processing {url}: {e}")
            return None
