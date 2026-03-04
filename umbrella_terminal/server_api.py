"""Umbrella Terminal MCP Server (API Mode)

All operations go through Terminal API - no direct database access.
This is the production mode.
"""

import json
import time
from typing import Optional

from mcp.server.fastmcp import FastMCP

from .config import get_config
from .terminal_client import get_terminal_client, TerminalAPIResponse
from .window import (
    emit_startup, emit_connecting, emit_connected, emit_error,
    emit_ready, emit_query_start, emit_query_progress, emit_query_end,
)


# =============================================================================
# MCP SERVER
# =============================================================================

mcp = FastMCP("umbrella-terminal")


def _emit_api_progress(response: TerminalAPIResponse, rows: int = None):
    """Emit progress event for Terminal API call."""
    emit_query_progress(
        stage="terminal_api",
        detail=f"HTTP {response.status_code}",
        time_ms=response.response_time_ms,
        rows=rows or (len(response.data) if isinstance(response.data, list) else None),
    )


def _handle_response(response: TerminalAPIResponse, entity_name: str = "Entity") -> dict:
    """Handle Terminal API response, emitting events and returning data or error."""
    if not response.success:
        emit_query_end(
            success=False,
            error=response.error or f"HTTP {response.status_code}",
        )
        return {"error": response.error, "status_code": response.status_code}

    return response.data


# =============================================================================
# SEARCH TOOLS
# =============================================================================

@mcp.tool()
def search(
    query: str,
    domains: list[str] = None,
    entity_types: list[str] = None,
    limit: int = 10,
) -> dict:
    """Semantic search across Colorado legislation.

    Uses GraphRAG to find relevant statutes, rules, and bills.

    Args:
        query: Natural language search query
        domains: Filter by domains (e.g., ["healthcare", "criminal_justice"])
        entity_types: Filter by type (["statute", "rule", "bill"])
        limit: Maximum results (default: 10)

    Returns:
        Search results with relevance scores
    """
    emit_query_start("search", {"query": query, "domains": domains, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.search(
        query=query,
        domains=domains,
        entity_types=entity_types,
        limit=limit,
    )

    _emit_api_progress(response, rows=len(response.data.get("results", [])) if response.success else 0)

    if response.success:
        result_count = len(response.data.get("results", []))
        emit_query_end(
            success=True,
            summary=f"Found {result_count} results",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def search_summaries(
    query: str,
    entity_type: str = "statute",
    domains: list[str] = None,
    mechanism_tags: list[str] = None,
    actors: list[str] = None,
    limit: int = 10,
    include_attribution: bool = False,
) -> dict:
    """Search AI-generated summaries via vector similarity.

    Searches across statute, bill, and rule summaries using semantic matching.
    Supports filtering by policy domain, mechanism type, and affected actors.

    Args:
        query: Natural language search query
        entity_type: Corpus to search - "statute" (default), "bill", "rule", or "all"
        domains: Filter by policy domains (e.g., ["healthcare", "criminal_justice"])
        mechanism_tags: Filter by mechanism types (statutes/rules only, e.g., ["licensing", "penalty"])
        actors: Filter by affected parties (statutes/rules only, e.g., ["employers", "patients"])
        limit: Maximum results (1-50, default: 10)
        include_attribution: Include bill/vote context for statutes

    Returns:
        Matching summaries with similarity scores
    """
    emit_query_start("search_summaries", {"query": query, "entity_type": entity_type, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.search_summaries(
        query=query,
        entity_type=entity_type,
        domains=domains,
        mechanism_tags=mechanism_tags,
        actors=actors,
        limit=limit,
        include_attribution=include_attribution,
    )

    results = response.data.get("results", []) if response.success else []
    _emit_api_progress(response, rows=len(results))

    if response.success:
        emit_query_end(
            success=True,
            summary=f"Found {len(results)} summary results",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# ENTITY TOOLS
# =============================================================================

@mcp.tool()
def get_entity(entity_id: str) -> dict:
    """Get details for any legislative entity.

    Args:
        entity_id: Entity ID (e.g., "HB24-1353", "CRS-18-12-401", "CCR-214-1")

    Returns:
        Entity details including metadata and relationships
    """
    emit_query_start("get_entity", {"entity_id": entity_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_entity(entity_id)

    _emit_api_progress(response)

    if response.success:
        emit_query_end(
            success=True,
            summary=f"Entity: {entity_id}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, entity_id)


@mcp.tool()
def get_bill(bill_id: str) -> dict:
    """Get bill details with sponsors and vote summary.

    Args:
        bill_id: Bill ID (e.g., "HB24-1353")

    Returns:
        Bill details including title, sponsors, statute references, vote counts
    """
    emit_query_start("get_bill", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill(bill_id)

    _emit_api_progress(response)

    if response.success:
        title = response.data.get("title", "")[:50]
        emit_query_end(
            success=True,
            summary=f"Bill: {bill_id}\nTitle: {title}...",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_text(bill_id: str) -> dict:
    """Get full text of a bill.

    Args:
        bill_id: Bill ID (e.g., "HB24-1353")

    Returns:
        Full bill text from vector storage
    """
    emit_query_start("get_bill_text", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_text(bill_id)

    _emit_api_progress(response)

    if response.success:
        text_len = len(response.data.get("text", ""))
        emit_query_end(
            success=True,
            summary=f"Bill text: {text_len:,} characters",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_stakeholders(bill_id: str) -> dict:
    """Get stakeholder tags for a specific bill.

    Returns which stakeholder groups are affected by this bill,
    their stance (creates/removes regulation), and relevance level.

    Args:
        bill_id: Bill ID (e.g., "HB24-1353")

    Returns:
        Stakeholder categories and affected groups for this bill
    """
    emit_query_start("get_bill_stakeholders", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_stakeholders(bill_id)

    _emit_api_progress(response)

    if response.success:
        stakeholders = response.data.get("stakeholders", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(stakeholders)} stakeholder groups",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_statute(statute_id: str) -> dict:
    """Get statute details with full text.

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")

    Returns:
        Statute details including text and source bills
    """
    emit_query_start("get_statute", {"statute_id": statute_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute(statute_id)

    _emit_api_progress(response)

    if response.success:
        emit_query_end(
            success=True,
            summary=f"Statute: {statute_id}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


@mcp.tool()
def get_statute_summary(statute_id: str) -> dict:
    """Get AI-generated plain language summary of a statute.

    Returns a structured summary including what the statute does,
    who it affects, and key mechanisms.

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")

    Returns:
        AI-generated summary with key provisions and affected parties
    """
    emit_query_start("get_statute_summary", {"statute_id": statute_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute_summary(statute_id)

    _emit_api_progress(response)

    if response.success:
        emit_query_end(
            success=True,
            summary=f"Summary for statute: {statute_id}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


@mcp.tool()
def get_statute_mechanisms(statute_id: str) -> dict:
    """Get mechanism details for a statute.

    Returns the enforcement mechanisms, actors, conditions, and
    operational details of how the statute works.

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")

    Returns:
        Mechanism breakdown with actors, conditions, and enforcement details
    """
    emit_query_start("get_statute_mechanisms", {"statute_id": statute_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute_mechanisms(statute_id)

    _emit_api_progress(response)

    if response.success:
        mechanisms = response.data.get("mechanisms", [])
        emit_query_end(
            success=True,
            summary=f"Statute {statute_id}: {len(mechanisms)} mechanisms",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


@mcp.tool()
def get_statute_stakeholders(statute_id: str) -> dict:
    """Get stakeholders affected by a statute.

    Returns categorized stakeholder groups with their relationship
    to the statute (regulated, protected, enforcing, etc.).

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")

    Returns:
        Stakeholder categories and specific affected groups
    """
    emit_query_start("get_statute_stakeholders", {"statute_id": statute_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute_stakeholders(statute_id)

    _emit_api_progress(response)

    if response.success:
        stakeholders = response.data.get("stakeholders", [])
        emit_query_end(
            success=True,
            summary=f"Statute {statute_id}: {len(stakeholders)} stakeholder groups",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


@mcp.tool()
def get_statute_graph(statute_id: str, depth: int = 1) -> dict:
    """Get graph visualization data for a statute.

    Returns nodes and edges showing the statute's connections to
    bills, rules, legislators, and other entities.

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")
        depth: Expansion depth (default: 1)

    Returns:
        Graph data with nodes and edges
    """
    emit_query_start("get_statute_graph", {"statute_id": statute_id, "depth": depth})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute_graph(statute_id, depth=depth)

    _emit_api_progress(response)

    if response.success:
        nodes = response.data.get("nodes", [])
        edges = response.data.get("edges", [])
        emit_query_end(
            success=True,
            summary=f"Statute graph: {len(nodes)} nodes, {len(edges)} edges",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


# =============================================================================
# RULE TOOLS
# =============================================================================

@mcp.tool()
def get_rule(rule_id: str) -> dict:
    """Get rule details from the Colorado Code of Regulations.

    Args:
        rule_id: Rule ID (e.g., "CCR-214-1")

    Returns:
        Rule details including title, agency, enabling statutes
    """
    emit_query_start("get_rule", {"rule_id": rule_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_rule(rule_id)

    _emit_api_progress(response)

    if response.success:
        title = response.data.get("title", "")[:50]
        emit_query_end(
            success=True,
            summary=f"Rule: {rule_id}\nTitle: {title}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, rule_id)


@mcp.tool()
def get_rule_text(rule_id: str) -> dict:
    """Get full text of a rule from the Colorado Code of Regulations.

    Args:
        rule_id: Rule ID (e.g., "CCR-214-1")

    Returns:
        Full rule text from vector storage
    """
    emit_query_start("get_rule_text", {"rule_id": rule_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_rule_text(rule_id)

    _emit_api_progress(response)

    if response.success:
        text_len = len(response.data.get("text", ""))
        emit_query_end(
            success=True,
            summary=f"Rule {rule_id} text: {text_len:,} characters",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, rule_id)


@mcp.tool()
def get_rule_summary(rule_id: str) -> dict:
    """Get AI-generated plain language summary of a rule.

    Args:
        rule_id: Rule ID (e.g., "CCR-214-1")

    Returns:
        AI-generated summary with key provisions and affected parties
    """
    emit_query_start("get_rule_summary", {"rule_id": rule_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_rule_summary(rule_id)

    _emit_api_progress(response)

    if response.success:
        emit_query_end(
            success=True,
            summary=f"Summary for rule: {rule_id}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, rule_id)


@mcp.tool()
def get_rule_stakeholders(rule_id: str) -> dict:
    """Get stakeholders affected by a rule.

    Returns categorized stakeholder groups with their relationship
    to the rule (regulated, protected, enforcing, etc.).

    Args:
        rule_id: Rule ID (e.g., "CCR-214-1")

    Returns:
        Stakeholder categories and specific affected groups
    """
    emit_query_start("get_rule_stakeholders", {"rule_id": rule_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_rule_stakeholders(rule_id)

    _emit_api_progress(response)

    if response.success:
        stakeholders = response.data.get("stakeholders", [])
        emit_query_end(
            success=True,
            summary=f"Rule {rule_id}: {len(stakeholders)} stakeholder groups",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, rule_id)


@mcp.tool()
def get_rule_graph(rule_id: str, depth: int = 1) -> dict:
    """Get graph visualization data for a rule.

    Returns nodes and edges showing the rule's connections to
    enabling statutes, source bills, agency, and related entities.

    Args:
        rule_id: Rule ID (e.g., "CCR-214-1")
        depth: Expansion depth (default: 1)

    Returns:
        Graph data with nodes and edges
    """
    emit_query_start("get_rule_graph", {"rule_id": rule_id, "depth": depth})
    start = time.time()

    client = get_terminal_client()
    response = client.get_rule_graph(rule_id, depth=depth)

    _emit_api_progress(response)

    if response.success:
        nodes = response.data.get("nodes", [])
        edges = response.data.get("edges", [])
        emit_query_end(
            success=True,
            summary=f"Rule graph: {len(nodes)} nodes, {len(edges)} edges",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, rule_id)


# =============================================================================
# VOTE TOOLS
# =============================================================================

@mcp.tool()
def get_bill_votes(bill_id: str, chamber: str = None, reading: str = None) -> dict:
    """Get vote breakdown for a bill.

    Returns all legislators and their votes (yes/no/excused/absent).

    Args:
        bill_id: Bill ID (e.g., "HB24-1353")
        chamber: Filter by chamber ("house" or "senate")
        reading: Filter by reading (e.g., "second", "third")

    Returns:
        Vote counts and individual legislator votes
    """
    emit_query_start("get_bill_votes", {"bill_id": bill_id, "chamber": chamber, "reading": reading})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_votes(bill_id, chamber=chamber, reading=reading)

    _emit_api_progress(response)

    if response.success:
        data = response.data
        yes_count = data.get("yes_count", 0)
        no_count = data.get("no_count", 0)
        emit_query_end(
            success=True,
            summary=f"Votes: {yes_count} yes, {no_count} no",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_legislator_votes(
    legislator_id: str,
    domains: list[str] = None,
    session: str = None,
    bill_id: str = None,
    vote_type: str = None,
) -> dict:
    """Get voting history for a legislator.

    KEY INTELLIGENCE TOOL - Answers questions like:
    "How many times has this legislator voted for something that
    touches healthcare and what way did they vote?"

    Args:
        legislator_id: Legislator ID (e.g., "froelich_meghan")
        domains: Filter by domains (e.g., ["healthcare", "transportation"])
        session: Filter by session year (e.g., "2024")
        bill_id: Filter to specific bill
        vote_type: Filter by vote type (e.g., "yes", "no", "excused", "absent")

    Returns:
        Voting history with domain summaries
    """
    emit_query_start("get_legislator_votes", {
        "legislator_id": legislator_id,
        "domains": domains,
        "session": session,
        "vote_type": vote_type,
    })
    start = time.time()

    client = get_terminal_client()
    response = client.get_legislator_votes(
        legislator_id=legislator_id,
        domains=domains,
        session=session,
        bill_id=bill_id,
        vote_type=vote_type,
    )

    _emit_api_progress(response)

    if response.success:
        data = response.data
        total_votes = data.get("total_votes", 0)
        yes_pct = data.get("yes_percentage", 0)
        emit_query_end(
            success=True,
            summary=f"Legislator: {legislator_id}\nVotes: {total_votes} total ({yes_pct:.0f}% yes)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, legislator_id)


# =============================================================================
# ATTRIBUTION TOOLS
# =============================================================================

@mcp.tool()
def trace_chain(entity_id: str, direction: str = "upstream", include_references: bool = False) -> dict:
    """Trace the full attribution chain for an entity.

    THE CORE ACCOUNTABILITY TOOL - Answers "Who is responsible?"

    Traces: Rule -> Statute -> Bill -> Legislators who voted YES

    Args:
        entity_id: Entity ID (bill, statute, or rule)
        direction: Chain direction - "upstream" (rule->bill->legislators, default),
            "downstream" (bill->statutes->rules->agencies), or "both"
        include_references: Include statutory references

    Returns:
        Full attribution chain with legislators
    """
    emit_query_start("trace_chain", {"entity_id": entity_id, "direction": direction})
    start = time.time()

    client = get_terminal_client()
    response = client.trace_chain(entity_id, direction=direction, include_references=include_references)

    _emit_api_progress(response)

    if response.success:
        chain = response.data
        legs = chain.get("legislators", [])
        emit_query_end(
            success=True,
            summary=f"Chain for: {entity_id}\nLegislators responsible: {len(legs)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, entity_id)


@mcp.tool()
def find_path(from_entity: str, to_entity: str, max_depth: int = 5) -> dict:
    """Find shortest path between two entities.

    Useful for understanding how entities are connected.

    Args:
        from_entity: Starting entity ID
        to_entity: Target entity ID
        max_depth: Maximum path length (default: 5)

    Returns:
        Path with nodes and relationships
    """
    emit_query_start("find_path", {"from": from_entity, "to": to_entity})
    start = time.time()

    client = get_terminal_client()
    response = client.find_path(from_entity, to_entity, max_depth=max_depth)

    _emit_api_progress(response)

    if response.success:
        path_len = len(response.data.get("nodes", []))
        emit_query_end(
            success=True,
            summary=f"Path found: {path_len} nodes",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# BROWSE TOOLS
# =============================================================================

@mcp.tool()
def list_domains(session: str = None) -> dict:
    """List all legislative domains with bill counts.

    Args:
        session: Filter by session year (optional)

    Returns:
        20 canonical domains with bill counts
    """
    emit_query_start("list_domains", {"session": session})
    start = time.time()

    client = get_terminal_client()
    response = client.list_domains(session=session)

    _emit_api_progress(response, rows=len(response.data.get("domains", [])) if response.success else 0)

    if response.success:
        domains = response.data.get("domains", [])
        emit_query_end(
            success=True,
            summary=f"Domains: {len(domains)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def list_bills(
    domain: str,
    page: int = 1,
    page_size: int = 20,
    session: str = None,
    chamber: str = None,
    sponsor: str = None,
) -> dict:
    """List bills in a domain with pagination.

    Args:
        domain: Domain name (e.g., "healthcare", "criminal_justice")
        page: Page number (default: 1)
        page_size: Bills per page (default: 20)
        session: Filter by session year
        chamber: Filter by chamber ("house" or "senate")
        sponsor: Filter by sponsor legislator ID (e.g., "froelich_meghan")

    Returns:
        Paginated list of bills in the domain
    """
    emit_query_start("list_bills", {"domain": domain, "page": page, "session": session, "chamber": chamber, "sponsor": sponsor})
    start = time.time()

    client = get_terminal_client()
    response = client.list_domain_bills(
        domain=domain,
        page=page,
        page_size=page_size,
        session=session,
        chamber=chamber,
        sponsor=sponsor,
    )

    _emit_api_progress(response, rows=len(response.data.get("bills", [])) if response.success else 0)

    if response.success:
        bills = response.data.get("bills", [])
        total = response.data.get("total", len(bills))
        emit_query_end(
            success=True,
            summary=f"Bills in {domain}: {len(bills)} (page {page}, {total} total)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def list_legislators(
    chamber: str = None,
    party: str = None,
    district: str = None,
) -> dict:
    """List legislators with optional filters.

    Args:
        chamber: Filter by chamber ("house" or "senate")
        party: Filter by party ("D" or "R")
        district: Filter by district

    Returns:
        List of legislators
    """
    emit_query_start("list_legislators", {"chamber": chamber, "party": party, "district": district})
    start = time.time()

    client = get_terminal_client()
    response = client.list_legislators(chamber=chamber, party=party, district=district)

    _emit_api_progress(response, rows=len(response.data.get("legislators", [])) if response.success else 0)

    if response.success:
        legs = response.data.get("legislators", [])
        emit_query_end(
            success=True,
            summary=f"Legislators: {len(legs)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_legislator(legislator_id: str) -> dict:
    """Get detailed legislator profile.

    Args:
        legislator_id: Legislator ID (e.g., "froelich_meghan")

    Returns:
        Legislator profile with party, chamber, district, committees
    """
    emit_query_start("get_legislator", {"legislator_id": legislator_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_legislator(legislator_id)

    _emit_api_progress(response)

    if response.success:
        data = response.data
        name = data.get("full_name", legislator_id)
        party = data.get("party", "?")
        chamber = data.get("chamber", "?")
        emit_query_end(
            success=True,
            summary=f"{name} ({party}) - {chamber}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, legislator_id)


# =============================================================================
# STAKEHOLDER TOOLS
# =============================================================================

@mcp.tool()
def get_stakeholder_taxonomy() -> dict:
    """Get the full stakeholder taxonomy.

    Returns all 31 stakeholder categories and ~112 specific values
    used to tag bills, statutes, and rules by who they affect.

    Returns:
        Complete taxonomy with categories and their values
    """
    emit_query_start("get_stakeholder_taxonomy", {})
    start = time.time()

    client = get_terminal_client()
    response = client.get_stakeholder_taxonomy()

    _emit_api_progress(response)

    if response.success:
        categories = response.data.get("categories", [])
        emit_query_end(
            success=True,
            summary=f"Taxonomy: {len(categories)} categories",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def list_stakeholder_categories() -> dict:
    """List stakeholder categories with bill counts.

    Returns category names and the number of bills tagged with each,
    useful for understanding which stakeholder groups have the most
    legislative activity.

    Returns:
        Categories with bill counts and descriptions
    """
    emit_query_start("list_stakeholder_categories", {})
    start = time.time()

    client = get_terminal_client()
    response = client.list_stakeholder_categories()

    _emit_api_progress(response)

    if response.success:
        categories = response.data.get("categories", [])
        emit_query_end(
            success=True,
            summary=f"Stakeholder categories: {len(categories)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_stakeholder_category(category: str) -> dict:
    """Get detailed info for a stakeholder category.

    Returns all values within a category, with bill counts and
    descriptions for each value.

    Args:
        category: Stakeholder category (e.g., "firearms_hunting", "healthcare_patients")

    Returns:
        Category details with all values and their bill counts
    """
    emit_query_start("get_stakeholder_category", {"category": category})
    start = time.time()

    client = get_terminal_client()
    response = client.get_stakeholder_category(category)

    _emit_api_progress(response)

    if response.success:
        values = response.data.get("values", [])
        emit_query_end(
            success=True,
            summary=f"Category {category}: {len(values)} values",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, category)


@mcp.tool()
def get_stakeholder_bills(
    category: str,
    value: str,
    page: int = 1,
    page_size: int = 20,
    stance: str = None,
    relevance: str = None,
) -> dict:
    """Get bills affecting a specific stakeholder group.

    Find all bills that impact a particular stakeholder type,
    with optional filtering by regulatory stance and relevance.

    Args:
        category: Stakeholder category (e.g., "firearms_hunting")
        value: Specific stakeholder type (e.g., "Gun owners")
        page: Page number (default: 1)
        page_size: Results per page (default: 20)
        stance: Filter by stance ("creates_regulation", "removes_regulation", "modifies_regulation")
        relevance: Filter by relevance ("direct", "indirect")

    Returns:
        Paginated list of bills affecting this stakeholder
    """
    emit_query_start("get_stakeholder_bills", {"category": category, "value": value, "page": page})
    start = time.time()

    client = get_terminal_client()
    response = client.get_stakeholder_bills(
        category=category,
        value=value,
        page=page,
        page_size=page_size,
        stance=stance,
        relevance=relevance,
    )

    _emit_api_progress(response)

    if response.success:
        bills = response.data.get("bills", [])
        total = response.data.get("total", len(bills))
        emit_query_end(
            success=True,
            summary=f"Stakeholder {value}: {total} bills (page {page})",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, f"{category}/{value}")


# =============================================================================
# MECHANISM TOOLS
# =============================================================================

@mcp.tool()
def list_mechanism_tags(category: str = None, limit: int = 50) -> dict:
    """List mechanism tags with usage counts.

    Mechanism tags describe how laws and rules operate (e.g., licensing,
    penalty, reporting requirement). Useful for finding entities by
    their operational characteristics.

    Args:
        category: Filter by mechanism category (optional)
        limit: Maximum tags to return (default: 50)

    Returns:
        Mechanism tags with usage counts
    """
    emit_query_start("list_mechanism_tags", {"category": category, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.list_mechanism_tags(category=category, limit=limit)

    _emit_api_progress(response)

    if response.success:
        tags = response.data.get("tags", [])
        emit_query_end(
            success=True,
            summary=f"Mechanism tags: {len(tags)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def list_mechanism_categories() -> dict:
    """Get mechanism tag category definitions.

    Returns the hierarchy of mechanism categories used to classify
    how laws and rules operate.

    Returns:
        Mechanism categories with descriptions
    """
    emit_query_start("list_mechanism_categories", {})
    start = time.time()

    client = get_terminal_client()
    response = client.list_mechanism_categories()

    _emit_api_progress(response)

    if response.success:
        categories = response.data.get("categories", [])
        emit_query_end(
            success=True,
            summary=f"Mechanism categories: {len(categories)}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# GEOCODING TOOLS
# =============================================================================

@mcp.tool()
def lookup_districts(address: str) -> dict:
    """Look up legislative districts by street address.

    Given a Colorado address, returns the state House and Senate
    districts, along with the legislators representing those districts.

    Args:
        address: Street address in Colorado (e.g., "1700 Lincoln St, Denver, CO 80203")

    Returns:
        House and Senate district info with current legislators
    """
    emit_query_start("lookup_districts", {"address": address})
    start = time.time()

    client = get_terminal_client()
    response = client.lookup_districts(address)

    _emit_api_progress(response)

    if response.success:
        house = response.data.get("house_district", "?")
        senate = response.data.get("senate_district", "?")
        emit_query_end(
            success=True,
            summary=f"Districts: House {house}, Senate {senate}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, address)


# =============================================================================
# BATCH TOOLS
# =============================================================================

@mcp.tool()
def batch_get_entities(
    entity_ids: list[str],
    include_text: bool = True,
    include_relationships: bool = True,
) -> dict:
    """Batch retrieve multiple entities in a single request.

    Efficient way to fetch details for many entities at once
    instead of making individual get_entity calls.

    Args:
        entity_ids: List of entity IDs (e.g., ["HB24-1353", "CRS-18-12-401"])
        include_text: Include full text for each entity (default: True)
        include_relationships: Include relationship data (default: True)

    Returns:
        Map of entity_id to entity details
    """
    emit_query_start("batch_get_entities", {"count": len(entity_ids)})
    start = time.time()

    client = get_terminal_client()
    response = client.batch_get_entities(
        entity_ids=entity_ids,
        include_text=include_text,
        include_relationships=include_relationships,
    )

    _emit_api_progress(response)

    if response.success:
        entities = response.data.get("entities", {})
        emit_query_end(
            success=True,
            summary=f"Batch: {len(entities)} entities retrieved",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def batch_get_neighbors(
    entity_ids: list[str],
    directions: list[str] = None,
    rel_type_filter: list[str] = None,
) -> dict:
    """Batch retrieve neighbors for multiple entities in a single request.

    Efficient way to explore the graph around many entities at once.

    Args:
        entity_ids: List of entity IDs to get neighbors for
        directions: Relationship directions per entity (default: ["both"])
        rel_type_filter: Filter by relationship types (e.g., ["SPONSORS", "AMENDED_BY"])

    Returns:
        Map of entity_id to neighbor data (nodes and edges)
    """
    emit_query_start("batch_get_neighbors", {"count": len(entity_ids)})
    start = time.time()

    client = get_terminal_client()
    response = client.batch_get_neighbors(
        entity_ids=entity_ids,
        directions=directions,
        rel_type_filter=rel_type_filter,
    )

    _emit_api_progress(response)

    if response.success:
        results = response.data.get("results", {})
        emit_query_end(
            success=True,
            summary=f"Batch neighbors: {len(results)} entities",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# GRAPH TOOLS
# =============================================================================

@mcp.tool()
def graph_search(
    query: str,
    entity_type: str = None,
    limit: int = 40,
) -> dict:
    """Search entities by name or ID.

    Useful for finding entities when you know part of the name/ID.

    Args:
        query: Search term (e.g., "healthcare", "HB24")
        entity_type: Filter by type (bill, legislator, statute, rule)
        limit: Maximum results (default: 40)

    Returns:
        Matching entities
    """
    emit_query_start("graph_search", {"query": query, "entity_type": entity_type})
    start = time.time()

    client = get_terminal_client()
    response = client.graph_search(query=query, entity_type=entity_type, limit=limit)

    _emit_api_progress(response, rows=len(response.data.get("results", [])) if response.success else 0)

    if response.success:
        results = response.data.get("results", [])
        emit_query_end(
            success=True,
            summary=f"Found {len(results)} entities",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_neighbors(entity_id: str, relationship_types: list[str] = None, direction: str = "both", limit: int = 80) -> dict:
    """Get entities connected to a given entity.

    Useful for exploring the graph around an entity.

    Args:
        entity_id: Entity ID
        relationship_types: Filter by relationship types (e.g., ["AMENDED_BY", "SPONSORS"])
        direction: Relationship direction - "both" (default), "in", or "out"
        limit: Maximum neighbors to return (default: 80)

    Returns:
        Connected entities and relationships
    """
    emit_query_start("get_neighbors", {"entity_id": entity_id, "direction": direction, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.get_entity_neighbors(entity_id, relationship_types=relationship_types, direction=direction, limit=limit)

    _emit_api_progress(response)

    if response.success:
        nodes = response.data.get("nodes", [])
        edges = response.data.get("edges", [])
        emit_query_end(
            success=True,
            summary=f"Neighbors: {len(nodes)} nodes, {len(edges)} edges",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, entity_id)


# =============================================================================
# LOBBY TOOLS
# =============================================================================

@mcp.tool()
def get_bill_lobby_positions(bill_id: str) -> dict:
    """Get lobbying positions filed for/against a bill.

    Shows which organizations hired lobbyists to support or oppose a bill,
    and which lobbyists filed positions.

    Args:
        bill_id: Bill ID (e.g., "HB24-1353")

    Returns:
        Lobbying positions with client, firm, and lobbyist details
    """
    emit_query_start("get_bill_lobby_positions", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_lobby_positions(bill_id)

    _emit_api_progress(response)

    if response.success:
        positions = response.data.get("positions", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(positions)} lobby positions",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_lobby_client(client_id: str) -> dict:
    """Get a lobbying client (organization that hires lobbyists).

    Args:
        client_id: Lobby client ID

    Returns:
        Client profile with bills lobbied and firms/lobbyists hired
    """
    emit_query_start("get_lobby_client", {"client_id": client_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_lobby_client(client_id)

    _emit_api_progress(response)

    if response.success:
        name = response.data.get("name", client_id)
        emit_query_end(
            success=True,
            summary=f"Lobby client: {name}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, client_id)


@mcp.tool()
def search_lobby_clients(query: str, limit: int = 20) -> dict:
    """Search lobbying clients by name.

    Find organizations that have hired lobbyists in Colorado.

    Args:
        query: Search term (e.g., "energy", "hospital", "Xcel")
        limit: Maximum results (default: 20)

    Returns:
        Matching lobbying clients
    """
    emit_query_start("search_lobby_clients", {"query": query, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.search_lobby_clients(query=query, limit=limit)

    _emit_api_progress(response, rows=len(response.data.get("clients", [])) if response.success else 0)

    if response.success:
        clients = response.data.get("clients", [])
        emit_query_end(
            success=True,
            summary=f"Found {len(clients)} lobby clients",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_lobbying_firm(firm_id: str) -> dict:
    """Get a lobbying firm and its lobbyists.

    Args:
        firm_id: Lobbying firm ID

    Returns:
        Firm profile with lobbyists and clients represented
    """
    emit_query_start("get_lobbying_firm", {"firm_id": firm_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_lobbying_firm(firm_id)

    _emit_api_progress(response)

    if response.success:
        name = response.data.get("name", firm_id)
        emit_query_end(
            success=True,
            summary=f"Lobbying firm: {name}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, firm_id)


@mcp.tool()
def get_lobbyist(lobbyist_id: str) -> dict:
    """Get a lobbyist's profile, positions, and clients.

    Args:
        lobbyist_id: Lobbyist ID

    Returns:
        Lobbyist profile with positions filed and clients represented
    """
    emit_query_start("get_lobbyist", {"lobbyist_id": lobbyist_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_lobbyist(lobbyist_id)

    _emit_api_progress(response)

    if response.success:
        name = response.data.get("name", lobbyist_id)
        emit_query_end(
            success=True,
            summary=f"Lobbyist: {name}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, lobbyist_id)


# =============================================================================
# BILL EXTRAS
# =============================================================================

@mcp.tool()
def list_session_bills(session: str, page: int = 1, limit: int = 50, status: str = None, chamber: str = None, sort: str = "bill_id") -> dict:
    """List all bills in a legislative session with optional filters.

    Args:
        session: Legislative session year (e.g., "2026")
        page: Page number (default 1)
        limit: Results per page (1-100, default 50)
        status: Filter by bill status (e.g., "IN_COMMITTEE", "PASSED")
        chamber: Filter by chamber ("house" or "senate")
        sort: Sort field ("bill_id", "introduced_date", "status")

    Returns:
        Paginated list of bills with metadata, sponsors, domains, and status
    """
    emit_query_start("list_session_bills", {"session": session, "status": status, "chamber": chamber})
    start = time.time()

    client = get_terminal_client()
    response = client.list_session_bills(session=session, page=page, limit=limit, status=status, chamber=chamber, sort=sort)

    _emit_api_progress(response, rows=len(response.data.get("bills", [])) if response.success else 0)

    if response.success:
        total = response.data.get("total", 0)
        bill_count = len(response.data.get("bills", []))
        emit_query_end(
            success=True,
            summary=f"Session {session}: {bill_count} bills (page {page}, {total} total)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, session)


@mcp.tool()
def get_bill_history(bill_id: str) -> dict:
    """Get the chronological legislative action history for a bill.

    Returns introduction, committee actions, floor votes, amendments, and governor actions
    in chronological order.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        List of legislative actions with dates, chambers, vote counts, and status transitions
    """
    emit_query_start("get_bill_history", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_history(bill_id)

    _emit_api_progress(response)

    if response.success:
        actions = response.data.get("actions", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(actions)} actions",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_amendments(bill_id: str) -> dict:
    """Get amendments filed for a bill with sponsor attribution.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Amendments with status, sponsor details, chamber, committee, and PDF links
    """
    emit_query_start("get_bill_amendments", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_amendments(bill_id)

    _emit_api_progress(response)

    if response.success:
        amendments = response.data.get("amendments", [])
        summary_data = response.data.get("summary", {})
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(amendments)} amendments ({summary_data.get('passed', 0)} passed)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_graph(bill_id: str, depth: int = 1) -> dict:
    """Get graph visualization data for a bill showing its relationships.

    Returns nodes and edges for rendering bill → sponsors, statutes, versions, rules.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")
        depth: Graph traversal depth (1-3, default 1)

    Returns:
        Nodes and edges for graph visualization (D3/cytoscape format)
    """
    emit_query_start("get_bill_graph", {"bill_id": bill_id, "depth": depth})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_graph(bill_id, depth=depth)

    _emit_api_progress(response)

    if response.success:
        nodes = response.data.get("nodes", [])
        edges = response.data.get("edges", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id} graph: {len(nodes)} nodes, {len(edges)} edges",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_proposed_changes(bill_id: str) -> dict:
    """Get what statute changes a bill proposes (create, amend, repeal).

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Proposed changes grouped by type with statute references and change summaries
    """
    emit_query_start("get_bill_proposed_changes", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_proposed_changes(bill_id)

    _emit_api_progress(response)

    if response.success:
        summary_data = response.data.get("summary", {})
        total = summary_data.get("total", 0)
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {total} proposed changes",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_summary(bill_id: str) -> dict:
    """Get an AI-generated plain language summary of a bill.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Plain language summary of what the bill does
    """
    emit_query_start("get_bill_summary", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_summary(bill_id)

    _emit_api_progress(response)

    if response.success:
        has_summary = response.data.get("has_summary", False)
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: summary {'available' if has_summary else 'not available'}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_sponsors(bill_id: str, version: str = None) -> dict:
    """Get bill sponsors with full legislator details.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")
        version: Bill version type (e.g., "introduced", "engrossed"). Defaults to current.

    Returns:
        Sponsors with legislator ID, name, party, chamber, district, sponsor type and order
    """
    emit_query_start("get_bill_sponsors", {"bill_id": bill_id, "version": version})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_sponsors(bill_id, version=version)

    _emit_api_progress(response)

    if response.success:
        sponsors = response.data.get("sponsors", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(sponsors)} sponsors",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_statutes(bill_id: str) -> dict:
    """Get statutes affected by a bill with change type counts.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Statutes grouped by ID with change types (amend, create, repeal) and counts
    """
    emit_query_start("get_bill_statutes", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_statutes(bill_id)

    _emit_api_progress(response)

    if response.success:
        statutes = response.data.get("statutes", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: affects {len(statutes)} statutes",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_statute_changes(bill_id: str) -> dict:
    """Get actual text diffs showing how a bill changes statute language.

    Returns deleted and added text extracted from bill HTML formatting,
    with affected subsections and confidence scores.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Statute change diffs with deleted_text, added_text, affected subsections
    """
    emit_query_start("get_bill_statute_changes", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_statute_changes(bill_id)

    _emit_api_progress(response)

    if response.success:
        change_count = response.data.get("change_count", 0)
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {change_count} statute text changes",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_bill_versions(bill_id: str) -> dict:
    """Get version history for a bill (introduced, engrossed, enrolled, etc.).

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")

    Returns:
        Ordered list of bill versions with type, date, and analysis confidence
    """
    emit_query_start("get_bill_versions", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_versions(bill_id)

    _emit_api_progress(response)

    if response.success:
        versions = response.data.get("versions", [])
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {len(versions)} versions",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


# =============================================================================
# STATUTE EXTRAS
# =============================================================================

@mcp.tool()
def get_statute_proposed_changes(statute_id: str) -> dict:
    """Get pending bills that would modify, create, or repeal this statute.

    Includes conflict detection when multiple bills target the same statute.

    Args:
        statute_id: Statute ID (e.g., "CRS-18-12-401")

    Returns:
        Proposed changes from bills with conflict detection and change summaries
    """
    emit_query_start("get_statute_proposed_changes", {"statute_id": statute_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_statute_proposed_changes(statute_id)

    _emit_api_progress(response)

    if response.success:
        changes = response.data.get("proposed_changes", [])
        conflict = response.data.get("conflict_detected", False)
        emit_query_end(
            success=True,
            summary=f"Statute {statute_id}: {len(changes)} proposed changes{' (CONFLICT)' if conflict else ''}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, statute_id)


# =============================================================================
# DISTRICTS & COMMITTEES
# =============================================================================

@mcp.tool()
def list_districts(chamber: str = None) -> dict:
    """List Colorado legislative districts (65 House + 35 Senate).

    Args:
        chamber: Filter by chamber ("house" or "senate"). Omit for all districts.

    Returns:
        List of districts with current legislator info
    """
    emit_query_start("list_districts", {"chamber": chamber})
    start = time.time()

    client = get_terminal_client()
    response = client.list_districts(chamber=chamber)

    _emit_api_progress(response, rows=len(response.data.get("districts", [])) if response.success else 0)

    if response.success:
        districts = response.data.get("districts", [])
        emit_query_end(
            success=True,
            summary=f"{len(districts)} districts",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_district_legislators(district_id: str, current_only: bool = None) -> dict:
    """Get legislators who represent or have represented a district.

    Args:
        district_id: District ID (e.g., "HD-018" for House District 18, "SD-005" for Senate District 5)
        current_only: If true, only return currently serving legislators

    Returns:
        Legislators with party, term dates, and current status
    """
    emit_query_start("get_district_legislators", {"district_id": district_id, "current_only": current_only})
    start = time.time()

    client = get_terminal_client()
    response = client.get_district_legislators(district_id, current_only=current_only)

    _emit_api_progress(response)

    if response.success:
        legislators = response.data.get("legislators", [])
        emit_query_end(
            success=True,
            summary=f"District {district_id}: {len(legislators)} legislators",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, district_id)


@mcp.tool()
def list_committees(chamber: str = None, committee_type: str = None) -> dict:
    """List legislative committees.

    Args:
        chamber: Filter by chamber ("house", "senate", or "joint")
        committee_type: Filter by type ("reference" or "joint")

    Returns:
        List of committees with chamber and type info
    """
    emit_query_start("list_committees", {"chamber": chamber, "committee_type": committee_type})
    start = time.time()

    client = get_terminal_client()
    response = client.list_committees(chamber=chamber, committee_type=committee_type)

    _emit_api_progress(response, rows=len(response.data.get("committees", [])) if response.success else 0)

    if response.success:
        committees = response.data.get("committees", [])
        emit_query_end(
            success=True,
            summary=f"{len(committees)} committees",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# STAKEHOLDER STATUTES
# =============================================================================

@mcp.tool()
def get_stakeholder_statutes(category: str, value: str = None, domain: str = None, stance: str = None, relevance: str = None, page: int = 1, page_size: int = 20) -> dict:
    """Get statutes affecting a stakeholder category. The statute-side counterpart to get_stakeholder_bills.

    Args:
        category: Stakeholder category (e.g., "firearms_hunting", "construction_trades")
        value: Specific stakeholder type (e.g., "Gun owners", "Electricians")
        domain: Filter by policy domain
        stance: Filter by regulatory stance ("creates_regulation", "removes_regulation", "modifies_regulation", "neutral")
        relevance: Filter by relevance ("direct" or "indirect")
        page: Page number (default 1)
        page_size: Results per page (1-100, default 20)

    Returns:
        Paginated statutes with relevance, stance, and excerpt for each
    """
    emit_query_start("get_stakeholder_statutes", {"category": category, "value": value, "domain": domain})
    start = time.time()

    client = get_terminal_client()
    response = client.get_stakeholder_statutes(category=category, value=value, domain=domain, stance=stance, relevance=relevance, page=page, page_size=page_size)

    _emit_api_progress(response, rows=len(response.data.get("statutes", [])) if response.success else 0)

    if response.success:
        total = response.data.get("total_count", 0)
        statutes = response.data.get("statutes", [])
        emit_query_end(
            success=True,
            summary=f"Stakeholder {category}: {len(statutes)} statutes (page {page}, {total} total)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, category)


# =============================================================================
# FINANCE
# =============================================================================

@mcp.tool()
def get_legislator_contributors(legislator_id: str, limit: int = 20, min_amount: float = None, donor_type: str = None) -> dict:
    """Get top campaign contributors for a legislator.

    Args:
        legislator_id: Legislator ID (e.g., "froelich_meghan")
        limit: Max contributors to return (1-100, default 20)
        min_amount: Minimum total contribution amount filter
        donor_type: Filter by donor type ("individual", "organization", or "committee")

    Returns:
        Total raised, unique donor count, and ranked contributor list with amounts and dates
    """
    emit_query_start("get_legislator_contributors", {"legislator_id": legislator_id, "limit": limit, "donor_type": donor_type})
    start = time.time()

    client = get_terminal_client()
    response = client.get_legislator_contributors(legislator_id, limit=limit, min_amount=min_amount, donor_type=donor_type)

    _emit_api_progress(response)

    if response.success:
        total_raised = response.data.get("total_raised", 0)
        contributors = response.data.get("contributors", [])
        emit_query_end(
            success=True,
            summary=f"Legislator {legislator_id}: ${total_raised:,.0f} raised, {len(contributors)} top contributors",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, legislator_id)


@mcp.tool()
def get_legislator_funding_timeline(legislator_id: str, start_year: int = None, end_year: int = None) -> dict:
    """Get monthly contribution timeline for a legislator.

    Args:
        legislator_id: Legislator ID (e.g., "froelich_meghan")
        start_year: Filter from year
        end_year: Filter to year

    Returns:
        Monthly entries with total amounts and contribution counts
    """
    emit_query_start("get_legislator_funding_timeline", {"legislator_id": legislator_id, "start_year": start_year, "end_year": end_year})
    start = time.time()

    client = get_terminal_client()
    response = client.get_legislator_timeline(legislator_id, start_year=start_year, end_year=end_year)

    _emit_api_progress(response)

    if response.success:
        entries = response.data.get("entries", [])
        emit_query_end(
            success=True,
            summary=f"Legislator {legislator_id}: {len(entries)} months of funding data",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, legislator_id)


@mcp.tool()
def get_campaign_committee(committee_id: str, limit: int = 20) -> dict:
    """Get campaign committee details with top donors.

    Args:
        committee_id: Committee ID (e.g., "comm_20240123" or raw TRACER CO_ID)
        limit: Max top donors to return (1-100, default 20)

    Returns:
        Committee info (name, type, candidate, totals) with top donors
    """
    emit_query_start("get_campaign_committee", {"committee_id": committee_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_finance_committee(committee_id, limit=limit)

    _emit_api_progress(response)

    if response.success:
        committee = response.data.get("committee", {})
        name = committee.get("committee_name", committee_id)
        emit_query_end(
            success=True,
            summary=f"Committee: {name}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, committee_id)


@mcp.tool()
def search_contributors(query: str, limit: int = 20) -> dict:
    """Search campaign contributors by donor name.

    Args:
        query: Donor name search (min 2 chars, case-insensitive)
        limit: Max results (1-100, default 20)

    Returns:
        Matching contributions with donor details, amounts, and recipient committees
    """
    emit_query_start("search_contributors", {"query": query, "limit": limit})
    start = time.time()

    client = get_terminal_client()
    response = client.search_contributors(query=query, limit=limit)

    _emit_api_progress(response, rows=len(response.data.get("results", [])) if response.success else 0)

    if response.success:
        total = response.data.get("total", 0)
        emit_query_end(
            success=True,
            summary=f"Found {total} contributions matching '{query}'",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, query)


@mcp.tool()
def get_bill_funding(bill_id: str, limit: int = 20) -> dict:
    """Get campaign funding data for legislators who voted on a bill.

    Cross-references Neo4j votes with Supabase campaign contributions to show
    who funded the YES voters vs NO voters.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")
        limit: Max contributors per side (1-100, default 20)

    Returns:
        Total funding for YES vs NO voters, with top donor lists for each side
    """
    emit_query_start("get_bill_funding", {"bill_id": bill_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_funding(bill_id, limit=limit)

    _emit_api_progress(response)

    if response.success:
        yes_total = response.data.get("total_yes_funding", 0)
        no_total = response.data.get("total_no_funding", 0)
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: YES voters ${yes_total:,.0f}, NO voters ${no_total:,.0f}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


# =============================================================================
# HEARINGS
# =============================================================================

@mcp.tool()
def list_open_hearings(chamber: str = None, committee: str = None, start_date: str = None, end_date: str = None, limit: int = 50) -> dict:
    """List hearings with testimony currently open.

    Args:
        chamber: Filter by chamber ("house" or "senate")
        committee: Filter by committee name (partial match)
        start_date: Filter from date (YYYY-MM-DD)
        end_date: Filter to date (YYYY-MM-DD)
        limit: Max results (1-200, default 50)

    Returns:
        Open hearings with bill info, committee, date/time, testimony status
    """
    emit_query_start("list_open_hearings", {"chamber": chamber, "committee": committee})
    start = time.time()

    client = get_terminal_client()
    response = client.get_open_hearings(chamber=chamber, committee=committee, start_date=start_date, end_date=end_date, limit=limit)

    _emit_api_progress(response, rows=len(response.data.get("hearings", [])) if response.success else 0)

    if response.success:
        total = response.data.get("total", 0)
        hearings = response.data.get("hearings", [])
        emit_query_end(
            success=True,
            summary=f"{len(hearings)} open hearings ({total} total)",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_hearing(hearing_id: str) -> dict:
    """Get detailed information about a specific hearing.

    Args:
        hearing_id: Hearing UUID

    Returns:
        Hearing details: date, time, committee, chamber, testimony status, source URL
    """
    emit_query_start("get_hearing", {"hearing_id": hearing_id})
    start = time.time()

    client = get_terminal_client()
    response = client.get_hearing(hearing_id)

    _emit_api_progress(response)

    if response.success:
        hearing = response.data.get("hearing", {})
        committee = hearing.get("committee", "Unknown")
        emit_query_end(
            success=True,
            summary=f"Hearing: {committee}",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, hearing_id)


@mcp.tool()
def get_bill_hearings(bill_id: str, include_past: bool = False) -> dict:
    """Get all hearings for a specific bill.

    Args:
        bill_id: Bill ID (e.g., "HB25-1353")
        include_past: Include hearings with closed testimony (default false)

    Returns:
        Hearings for this bill with dates, committees, and testimony status
    """
    emit_query_start("get_bill_hearings", {"bill_id": bill_id, "include_past": include_past})
    start = time.time()

    client = get_terminal_client()
    response = client.get_bill_hearings(bill_id, include_past=include_past)

    _emit_api_progress(response)

    if response.success:
        total = response.data.get("total", 0)
        emit_query_end(
            success=True,
            summary=f"Bill {bill_id}: {total} hearings",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, bill_id)


@mcp.tool()
def get_hearing_calendar(start_date: str, end_date: str, chamber: str = None) -> dict:
    """Get hearing calendar aggregated by date for a date range.

    Args:
        start_date: Start date (YYYY-MM-DD, required)
        end_date: End date (YYYY-MM-DD, required)
        chamber: Filter by chamber ("house" or "senate")

    Returns:
        Calendar entries by date with hearing counts, bills, and committees
    """
    emit_query_start("get_hearing_calendar", {"start_date": start_date, "end_date": end_date, "chamber": chamber})
    start = time.time()

    client = get_terminal_client()
    response = client.get_hearing_calendar(start_date=start_date, end_date=end_date, chamber=chamber)

    _emit_api_progress(response)

    if response.success:
        calendar = response.data.get("calendar", [])
        emit_query_end(
            success=True,
            summary=f"Calendar: {len(calendar)} days with hearings ({start_date} to {end_date})",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


@mcp.tool()
def get_committee_hearings(committee: str, include_past: bool = False, limit: int = 50) -> dict:
    """Get hearings for a specific committee.

    Args:
        committee: Committee name (partial match, e.g., "Judiciary")
        include_past: Include hearings with closed testimony (default false)
        limit: Max results (1-200, default 50)

    Returns:
        Hearings for this committee with bill info and testimony status
    """
    emit_query_start("get_committee_hearings", {"committee": committee, "include_past": include_past})
    start = time.time()

    client = get_terminal_client()
    response = client.get_committee_hearings(committee=committee, include_past=include_past, limit=limit)

    _emit_api_progress(response, rows=len(response.data.get("hearings", [])) if response.success else 0)

    if response.success:
        hearings = response.data.get("hearings", [])
        emit_query_end(
            success=True,
            summary=f"Committee '{committee}': {len(hearings)} hearings",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response, committee)


# =============================================================================
# STATS
# =============================================================================

@mcp.tool()
def get_corpus_stats(force_refresh: bool = False) -> dict:
    """Get aggregate statistics for the legislative corpus.

    Returns entity counts, relationship counts, vector table sizes, and domain breakdowns
    across Neo4j and Supabase.

    Args:
        force_refresh: Bypass 1-hour cache and recompute (default false)

    Returns:
        Neo4j counts (bills, statutes, rules, legislators, agencies, relationships),
        Supabase vector counts, and domain breakdown
    """
    emit_query_start("get_corpus_stats", {"force_refresh": force_refresh})
    start = time.time()

    client = get_terminal_client()
    response = client.get_corpus_stats(force_refresh=force_refresh)

    _emit_api_progress(response)

    if response.success:
        neo4j = response.data.get("neo4j", {})
        bills = neo4j.get("bills", {}).get("total", 0)
        statutes = neo4j.get("statutes", {}).get("total", 0)
        emit_query_end(
            success=True,
            summary=f"Corpus: {bills} bills, {statutes} statutes",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# HEALTH
# =============================================================================

@mcp.tool()
def health_check() -> dict:
    """Check Terminal API connectivity.

    Returns:
        Health status of Terminal API and its backends
    """
    emit_query_start("health_check", {})
    start = time.time()

    client = get_terminal_client()
    response = client.health_check()

    _emit_api_progress(response)

    if response.success:
        emit_query_end(
            success=True,
            summary="Terminal API healthy",
            size_kb=len(json.dumps(response.data)) / 1024,
            total_ms=int((time.time() - start) * 1000),
        )
        return response.data
    else:
        return _handle_response(response)


# =============================================================================
# STARTUP
# =============================================================================

def startup():
    """Run startup sequence with UI events."""
    config = get_config()

    # Emit startup event
    emit_startup(
        mode="terminal_api",
        api_url=config.terminal_api_url,
    )

    # Check Terminal API
    emit_connecting("Terminal API", config.terminal_api_url)
    client = get_terminal_client()
    response = client.health_check()

    if response.success:
        emit_connected("Terminal API", response.status_code, response.response_time_ms, "authenticated")
    else:
        emit_error("Terminal API", response.error or "Connection failed")

    # Ready
    emit_ready(tool_count=67)


def main():
    """Run the MCP server."""
    startup()
    mcp.run()


if __name__ == "__main__":
    main()
