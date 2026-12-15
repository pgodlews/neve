"""Thin distribution wrapper for the Névé ERA5 MCP server (`neve[mcp]`)."""
from neve.mcp.server import main

__version__ = "0.6.0"
__all__ = ["__version__", "main"]
