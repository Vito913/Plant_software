# Documentation MCP Server

This Model Context Protocol (MCP) server provides documentation retrieval for Python libraries including LangChain, LangGraph, and Pydantic. It allows AI assistants to access up-to-date documentation for these libraries.

## Features

- **Documentation Retrieval**: Fetch documentation content from official sources for:
  - LangChain
  - LangGraph
  - Pydantic
- **Caching**: Store retrieved documentation locally to minimize repeated requests
- **MCP Compatible**: Works with any AI assistant that supports the Model Context Protocol

## Installation

1. Make sure you have Python 3.8+ installed
2. Install dependencies:

```bash
# Using pip
pip install -r requirements.txt

# Or using uv (recommended)
uv sync
```

## Usage

### Starting the Server

To start the MCP server:

```powershell
# From the mcp directory
python -m src
```

### Connecting to an AI Assistant

This server exposes two tools:

- `get_docs`: Retrieve documentation for a specific topic in a specific library
- `list_supported_libraries`: List all libraries supported by this server

For Claude or other AI assistants that support MCP, use this configuration:

```json
{
  "servers": [
    {
      "name": "Documentation Retrieval Server",
      "command": "python -m src",
      "cwd": "path/to/mcp"
    }
  ]
}
```

### Using with VS Code

To use this MCP server with VS Code:

1. Install the server dependencies first:

```powershell
cd mcp
pip install -r requirements.txt
```

2. Start the MCP server in a terminal:

```powershell
python -m src
```

3. Configure VS Code to use the MCP server by adding the following to your VS Code settings.json:

```json
{
  "github.copilot.advanced": {
    "mcp.servers": [
      {
        "name": "Documentation Retrieval Server",
        "command": "python -m src",
        "cwd": "${workspaceFolder}/mcp"
      }
    ]
  }
}
```

Now VS Code's Copilot will be able to access documentation for LangChain, LangGraph, and Pydantic through this MCP server.

### Example Usage

Once connected to an AI assistant:

```
# To get documentation on chains in LangChain
await get_docs(query="chain", library="langchain")

# To get documentation on state machines in LangGraph
await get_docs(query="state_machine", library="langgraph")

# To get documentation on BaseModel in Pydantic
await get_docs(query="BaseModel", library="pydantic")

# To list all supported libraries
await list_supported_libraries()
```

## Extending

To add support for additional libraries, update the `DOCS_URLS` dictionary in `src/config.py` with the library name and its documentation URL.

```python
DOCS_URLS = {
    "langchain": "python.langchain.com/docs",
    "langgraph": "python.langchain.com/docs/langgraph",
    "pydantic": "docs.pydantic.dev/latest",
    "new-library": "docs.new-library.com",
}
```
