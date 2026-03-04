"""Umbrella Terminal - MCP Server for Legislative RAG

A FastMCP server exposing Colorado legislative data via the Model Context Protocol.
Enables Claude Code, Cursor, and other MCP clients to query:
- Bills, statutes, rules, legislators
- Vote records and accountability chains
- Semantic search across legislative corpus

Security by design: Read-only access via predefined queries only.
"""

__version__ = "0.1.0"
__author__ = "Umbrella Project"
