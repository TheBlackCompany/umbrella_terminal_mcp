"""Terminal API Client for Umbrella Terminal MCP Server.

All terminal operations go through Terminal API, which handles:
- Authentication (API keys via X-API-Key header)
- Rate limiting
- Tier enforcement
- Internal routing to Core API

No direct database access from terminal.
"""

import httpx
from typing import Optional, Any
from dataclasses import dataclass

from .config import get_config


@dataclass
class TerminalAPIResponse:
    """Response wrapper with metadata."""
    success: bool
    data: Any
    status_code: int
    response_time_ms: int
    error: Optional[str] = None


class TerminalAPIClient:
    """HTTP client for Terminal API."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if api_key:
            self.headers["X-API-Key"] = api_key

    def _get_client(self) -> httpx.Client:
        """Get HTTP client."""
        return httpx.Client(timeout=self.timeout, headers=self.headers)

    def _request(self, method: str, path: str, params: dict = None, json: dict = None) -> TerminalAPIResponse:
        """Make HTTP request with timing."""
        import time
        url = f"{self.base_url}{path}"

        start = time.time()
        try:
            with self._get_client() as client:
                response = client.request(method, url, params=params, json=json)
                elapsed_ms = int((time.time() - start) * 1000)

                if response.status_code >= 400:
                    return TerminalAPIResponse(
                        success=False,
                        data=None,
                        status_code=response.status_code,
                        response_time_ms=elapsed_ms,
                        error=response.text[:200],
                    )

                return TerminalAPIResponse(
                    success=True,
                    data=response.json(),
                    status_code=response.status_code,
                    response_time_ms=elapsed_ms,
                )

        except httpx.TimeoutException:
            elapsed_ms = int((time.time() - start) * 1000)
            return TerminalAPIResponse(
                success=False,
                data=None,
                status_code=0,
                response_time_ms=elapsed_ms,
                error="Request timeout",
            )
        except Exception as e:
            elapsed_ms = int((time.time() - start) * 1000)
            return TerminalAPIResponse(
                success=False,
                data=None,
                status_code=0,
                response_time_ms=elapsed_ms,
                error=str(e)[:200],
            )

    # =========================================================================
    # HEALTH
    # =========================================================================

    def health_check(self) -> TerminalAPIResponse:
        """Check Terminal API health."""
        return self._request("GET", "/health")

    # =========================================================================
    # SEARCH
    # =========================================================================

    def search(
        self,
        query: str,
        domains: list[str] = None,
        entity_types: list[str] = None,
        limit: int = 10,
    ) -> TerminalAPIResponse:
        """Semantic search via GraphRAG."""
        return self._request("POST", "/v1/search/quick", json={
            "query": query,
            "domains": domains or [],
            "entity_types": entity_types or ["statute", "rule", "bill"],
            "limit": limit,
        })

    # =========================================================================
    # GRAPH
    # =========================================================================

    def graph_search(
        self,
        query: str,
        entity_type: str = None,
        limit: int = 40,
    ) -> TerminalAPIResponse:
        """Search entities by name/ID."""
        params = {"query": query, "limit": limit}
        if entity_type:
            params["entity_type"] = entity_type
        return self._request("GET", "/v1/graph/search", params=params)

    def get_entity(self, entity_id: str) -> TerminalAPIResponse:
        """Get entity details."""
        return self._request("GET", f"/v1/graph/entity/{entity_id}")

    def get_entity_neighbors(
        self,
        entity_id: str,
        relationship_types: list[str] = None,
        direction: str = "both",
        limit: int = 80,
    ) -> TerminalAPIResponse:
        """Get connected entities with optional filtering."""
        params = {
            "direction": direction,
            "limit": limit,
        }
        if relationship_types:
            params["relationship_types"] = ",".join(relationship_types)
        return self._request("GET", f"/v1/graph/entity/{entity_id}/neighbors", params=params)

    def get_bill_votes(
        self,
        bill_id: str,
        chamber: str = None,
        reading: str = None,
    ) -> TerminalAPIResponse:
        """Get vote breakdown for a bill with optional filters."""
        params = {}
        if chamber:
            params["chamber"] = chamber
        if reading:
            params["reading"] = reading
        return self._request("GET", f"/v1/graph/votes/{bill_id}", params=params or None)

    def trace_chain(
        self,
        entity_id: str,
        direction: str = "upstream",
        include_references: bool = False,
    ) -> TerminalAPIResponse:
        """Trace attribution chain with configurable direction.

        Direction options:
        - upstream: Rule → Statute → Bill → Legislators (default)
        - downstream: Bill → Statutes → Rules → Agencies
        - both: All connected entities in both directions
        """
        return self._request("GET", f"/v1/graph/chain/{entity_id}", params={
            "direction": direction,
            "include_references": include_references,
        })

    def find_path(self, from_entity: str, to_entity: str, max_depth: int = 5) -> TerminalAPIResponse:
        """Find shortest path between entities."""
        return self._request("GET", "/v1/graph/path", params={
            "from_entity": from_entity,
            "to_entity": to_entity,
            "max_depth": max_depth,
        })

    # =========================================================================
    # INDEX
    # =========================================================================

    def list_domains(self, session: str = None) -> TerminalAPIResponse:
        """List all domains with bill counts."""
        params = {}
        if session:
            params["session"] = session
        return self._request("GET", "/v1/index/domains", params=params or None)

    def get_canonical_domains(self) -> TerminalAPIResponse:
        """Get canonical domain definitions."""
        return self._request("GET", "/v1/index/domains/canonical")

    def list_domain_bills(
        self,
        domain: str,
        page: int = 1,
        page_size: int = 20,
        session: str = None,
        chamber: str = None,
        sponsor: str = None,
    ) -> TerminalAPIResponse:
        """List bills in a domain with optional filters."""
        params = {"page": page, "page_size": page_size}
        if session:
            params["session"] = session
        if chamber:
            params["chamber"] = chamber
        if sponsor:
            params["sponsor"] = sponsor
        return self._request("GET", f"/v1/index/domains/{domain}/bills", params=params)

    def get_bill(self, bill_id: str) -> TerminalAPIResponse:
        """Get bill details."""
        return self._request("GET", f"/v1/index/bills/{bill_id}")

    def get_bill_text(self, bill_id: str) -> TerminalAPIResponse:
        """Get full bill text."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/text")

    def list_session_bills(
        self,
        session: str,
        page: int = 1,
        limit: int = 50,
        status: str = None,
        chamber: str = None,
        sort: str = "bill_id",
    ) -> TerminalAPIResponse:
        """List bills in a legislative session."""
        params = {"session": session, "page": page, "limit": limit, "sort": sort}
        if status:
            params["status"] = status
        if chamber:
            params["chamber"] = chamber
        return self._request("GET", "/v1/index/bills", params=params)

    def get_bill_history(self, bill_id: str) -> TerminalAPIResponse:
        """Get bill legislative action history."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/history")

    def get_bill_amendments(self, bill_id: str) -> TerminalAPIResponse:
        """Get bill amendments."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/amendments")

    def get_bill_graph(self, bill_id: str, depth: int = 1) -> TerminalAPIResponse:
        """Get bill graph visualization data."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/graph", params={"depth": depth})

    def get_bill_versions(self, bill_id: str) -> TerminalAPIResponse:
        """Get bill version history."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/versions")

    def get_bill_proposed_changes(self, bill_id: str) -> TerminalAPIResponse:
        """Get proposed statute changes from bill."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/proposed-changes")

    def get_bill_versions_available(self, bill_id: str) -> TerminalAPIResponse:
        """Get available bill text versions."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/versions/available")

    def get_bill_pages(self, bill_id: str, version: str = "introduced") -> TerminalAPIResponse:
        """Get bill text pages."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/pages", params={"version": version})

    def get_bill_summary(self, bill_id: str) -> TerminalAPIResponse:
        """Get AI-generated bill summary."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/summary")

    def get_bill_changes(self, bill_id: str, version: str = None) -> TerminalAPIResponse:
        """Get bill text changes between versions."""
        params = {}
        if version:
            params["version"] = version
        return self._request("GET", f"/v1/index/bills/{bill_id}/changes", params=params or None)

    def get_bill_sponsors(self, bill_id: str, version: str = None) -> TerminalAPIResponse:
        """Get bill sponsors with legislator details."""
        params = {}
        if version:
            params["version"] = version
        return self._request("GET", f"/v1/index/bills/{bill_id}/sponsors", params=params or None)

    def get_bill_statutes(self, bill_id: str) -> TerminalAPIResponse:
        """Get statutes affected by bill."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/statutes")

    def get_bill_statute_changes(self, bill_id: str) -> TerminalAPIResponse:
        """Get actual text diffs for statute changes."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/statute-changes")

    def get_statute(self, statute_id: str) -> TerminalAPIResponse:
        """Get statute details."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}")

    def get_statute_text(self, statute_id: str) -> TerminalAPIResponse:
        """Get full statute text."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/text")

    def get_statute_summary(self, statute_id: str) -> TerminalAPIResponse:
        """Get AI-generated statute summary."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/summary")

    def get_statute_mechanisms(self, statute_id: str) -> TerminalAPIResponse:
        """Get statute mechanism details (actors, conditions, enforcement)."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/mechanisms")

    def get_statute_stakeholders(self, statute_id: str) -> TerminalAPIResponse:
        """Get stakeholders affected by a statute."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/stakeholders")

    def get_statute_graph(self, statute_id: str, depth: int = 1) -> TerminalAPIResponse:
        """Get statute graph visualization data."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/graph", params={"depth": depth})

    def get_statute_proposed_changes(self, statute_id: str) -> TerminalAPIResponse:
        """Get proposed changes to a statute from pending bills."""
        return self._request("GET", f"/v1/index/statutes/{statute_id}/proposed-changes")

    # =========================================================================
    # RULES
    # =========================================================================

    def get_rule(self, rule_id: str) -> TerminalAPIResponse:
        """Get rule details from Neo4j."""
        return self._request("GET", f"/v1/index/rules/{rule_id}")

    def get_rule_text(self, rule_id: str) -> TerminalAPIResponse:
        """Get full rule text from rule_vectors."""
        return self._request("GET", f"/v1/index/rules/{rule_id}/text")

    def get_rule_summary(self, rule_id: str) -> TerminalAPIResponse:
        """Get AI-generated rule summary."""
        return self._request("GET", f"/v1/index/rules/{rule_id}/summary")

    def get_rule_stakeholders(self, rule_id: str) -> TerminalAPIResponse:
        """Get stakeholders affected by a rule."""
        return self._request("GET", f"/v1/index/rules/{rule_id}/stakeholders")

    def get_rule_graph(self, rule_id: str, depth: int = 1) -> TerminalAPIResponse:
        """Get rule graph visualization data (enabling statutes, agency, source bills)."""
        return self._request("GET", f"/v1/index/rules/{rule_id}/graph", params={"depth": depth})

    # =========================================================================
    # MECHANISM TAGS
    # =========================================================================

    def list_mechanism_tags(self, category: str = None, limit: int = 50) -> TerminalAPIResponse:
        """List mechanism tags with usage counts."""
        params = {"limit": limit}
        if category:
            params["category"] = category
        return self._request("GET", "/v1/index/mechanism-tags", params=params)

    def list_mechanism_categories(self) -> TerminalAPIResponse:
        """Get mechanism tag category definitions."""
        return self._request("GET", "/v1/index/mechanism-tags/categories")

    # =========================================================================
    # SUMMARY SEARCH
    # =========================================================================

    def search_summaries(
        self,
        query: str,
        entity_type: str = "statute",
        domains: list[str] = None,
        mechanism_tags: list[str] = None,
        actors: list[str] = None,
        limit: int = 10,
        include_attribution: bool = False,
    ) -> TerminalAPIResponse:
        """Search AI-generated summaries via vector similarity.

        Args:
            query: Search query
            entity_type: Corpus selector - "statute", "bill", "rule", or "all"
            domains: Filter by policy domains
            mechanism_tags: Filter by mechanism types (statutes/rules only)
            actors: Filter by affected parties (statutes/rules only)
            limit: Max results (1-50)
            include_attribution: Include bill/vote context (statutes only)
        """
        return self._request("POST", "/v1/search/summaries", json={
            "query": query,
            "entity_type": entity_type,
            "domains": domains,
            "mechanism_tags": mechanism_tags,
            "actors": actors,
            "limit": limit,
            "include_attribution": include_attribution,
        })

    # =========================================================================
    # GEOCODING
    # =========================================================================

    def geocoding_health(self) -> TerminalAPIResponse:
        """Check geocoding service health."""
        return self._request("GET", "/v1/geocoding/health")

    def lookup_districts(self, address: str) -> TerminalAPIResponse:
        """Look up legislative districts by address."""
        return self._request("POST", "/v1/geocoding/districts", json={"address": address})

    # =========================================================================
    # BATCH OPERATIONS
    # =========================================================================

    def batch_get_entities(
        self,
        entity_ids: list[str],
        include_text: bool = True,
        include_relationships: bool = True,
    ) -> TerminalAPIResponse:
        """Batch retrieve multiple entities."""
        return self._request("POST", "/v1/batch/entities", json={
            "entity_ids": entity_ids,
            "include_text": include_text,
            "include_relationships": include_relationships,
        })

    def batch_get_neighbors(
        self,
        entity_ids: list[str],
        directions: list[str] = None,
        rel_type_filter: list[str] = None,
    ) -> TerminalAPIResponse:
        """Batch retrieve neighbors for multiple entities."""
        return self._request("POST", "/v1/batch/neighbors", json={
            "entity_ids": entity_ids,
            "directions": directions or ["both"],
            "rel_type_filter": rel_type_filter,
        })

    # =========================================================================
    # LEGISLATORS
    # =========================================================================

    def list_legislators(
        self,
        chamber: str = None,
        district: str = None,
        party: str = None,
    ) -> TerminalAPIResponse:
        """List legislators with optional filters."""
        params = {}
        if chamber:
            params["chamber"] = chamber
        if district:
            params["district"] = district
        if party:
            params["party"] = party
        return self._request("GET", "/v1/index/legislators", params=params or None)

    def get_legislator(self, legislator_id: str) -> TerminalAPIResponse:
        """Get legislator details."""
        return self._request("GET", f"/v1/index/legislators/{legislator_id}")

    def get_legislator_votes(
        self,
        legislator_id: str,
        domains: list[str] = None,
        session: str = None,
        bill_id: str = None,
        vote_type: str = None,
    ) -> TerminalAPIResponse:
        """Get legislator voting history with optional filters."""
        params = {}
        if domains:
            params["domains"] = ",".join(domains)
        if session:
            params["session"] = session
        if bill_id:
            params["bill_id"] = bill_id
        if vote_type:
            params["vote_type"] = vote_type
        return self._request("GET", f"/v1/index/legislators/{legislator_id}/votes", params=params or None)

    # =========================================================================
    # STAKEHOLDERS
    # =========================================================================

    def get_stakeholder_taxonomy(self) -> TerminalAPIResponse:
        """Get full stakeholder taxonomy (31 categories, ~112 values)."""
        return self._request("GET", "/v1/index/stakeholders/taxonomy")

    def list_stakeholder_categories(self) -> TerminalAPIResponse:
        """List stakeholder categories with bill counts."""
        return self._request("GET", "/v1/index/stakeholders/categories")

    def get_stakeholder_category(self, category: str) -> TerminalAPIResponse:
        """Get detailed info for a stakeholder category."""
        return self._request("GET", f"/v1/index/stakeholders/categories/{category}")

    def get_stakeholder_bills(
        self,
        category: str,
        value: str,
        page: int = 1,
        page_size: int = 20,
        stance: str = None,
        relevance: str = None,
    ) -> TerminalAPIResponse:
        """Get bills affecting a specific stakeholder.

        Args:
            category: Stakeholder category (e.g., 'firearms_hunting')
            value: Specific stakeholder type (e.g., 'Gun owners')
            page: Page number
            page_size: Results per page
            stance: Filter by stance (creates_regulation, removes_regulation, etc.)
            relevance: Filter by relevance (direct, indirect)
        """
        params = {"page": page, "page_size": page_size}
        if stance:
            params["stance"] = stance
        if relevance:
            params["relevance"] = relevance
        return self._request("GET", f"/v1/index/stakeholders/{category}/{value}/bills", params=params)

    def get_bill_stakeholders(self, bill_id: str) -> TerminalAPIResponse:
        """Get stakeholder tags for a specific bill."""
        return self._request("GET", f"/v1/index/bills/{bill_id}/stakeholders")

    # =========================================================================
    # LOBBY
    # =========================================================================

    def get_bill_lobby_positions(self, bill_id: str) -> TerminalAPIResponse:
        """Get lobbying positions filed for/against a bill."""
        return self._request("GET", f"/v1/lobby/bill/{bill_id}/positions")

    def get_lobby_client(self, client_id: str) -> TerminalAPIResponse:
        """Get a lobbying client (organization that hires lobbyists)."""
        return self._request("GET", f"/v1/lobby/client/{client_id}")

    def search_lobby_clients(self, query: str, limit: int = 20) -> TerminalAPIResponse:
        """Search lobbying clients by name."""
        return self._request("POST", "/v1/lobby/client/search", json={"query": query, "limit": limit})

    def get_lobbying_firm(self, firm_id: str) -> TerminalAPIResponse:
        """Get a lobbying firm and its lobbyists."""
        return self._request("GET", f"/v1/lobby/firm/{firm_id}")

    def get_lobbyist(self, lobbyist_id: str) -> TerminalAPIResponse:
        """Get a lobbyist's profile, positions, and clients."""
        return self._request("GET", f"/v1/lobby/lobbyist/{lobbyist_id}")

    # =========================================================================
    # DISTRICTS & COMMITTEES
    # =========================================================================

    def list_districts(self, chamber: str = None) -> TerminalAPIResponse:
        """List legislative districts."""
        params = {}
        if chamber:
            params["chamber"] = chamber
        return self._request("GET", "/v1/index/districts", params=params or None)

    def get_district_legislators(self, district_id: str, current_only: bool = None) -> TerminalAPIResponse:
        """Get legislators for a district."""
        params = {}
        if current_only is not None:
            params["current_only"] = current_only
        return self._request("GET", f"/v1/index/districts/{district_id}/legislators", params=params or None)

    def list_committees(self, chamber: str = None, committee_type: str = None) -> TerminalAPIResponse:
        """List legislative committees."""
        params = {}
        if chamber:
            params["chamber"] = chamber
        if committee_type:
            params["committee_type"] = committee_type
        return self._request("GET", "/v1/index/committees", params=params or None)

    # =========================================================================
    # STAKEHOLDER STATUTES
    # =========================================================================

    def get_stakeholder_statutes(
        self,
        category: str,
        value: str = None,
        domain: str = None,
        stance: str = None,
        relevance: str = None,
        page: int = 1,
        page_size: int = 20,
    ) -> TerminalAPIResponse:
        """Get statutes affecting a stakeholder category."""
        params = {"page": page, "page_size": page_size}
        if value:
            params["value"] = value
        if domain:
            params["domain"] = domain
        if stance:
            params["stance"] = stance
        if relevance:
            params["relevance"] = relevance
        return self._request("GET", f"/v1/index/stakeholders/{category}/statutes", params=params)

    # =========================================================================
    # FINANCE
    # =========================================================================

    def get_legislator_contributors(
        self,
        legislator_id: str,
        limit: int = 20,
        min_amount: float = None,
        donor_type: str = None,
    ) -> TerminalAPIResponse:
        """Get top contributors for a legislator."""
        params = {"limit": limit}
        if min_amount:
            params["min_amount"] = min_amount
        if donor_type:
            params["donor_type"] = donor_type
        return self._request("GET", f"/v1/finance/legislator/{legislator_id}/contributors", params=params)

    def get_legislator_timeline(
        self,
        legislator_id: str,
        start_year: int = None,
        end_year: int = None,
    ) -> TerminalAPIResponse:
        """Get legislator funding timeline."""
        params = {}
        if start_year:
            params["start_year"] = start_year
        if end_year:
            params["end_year"] = end_year
        return self._request("GET", f"/v1/finance/legislator/{legislator_id}/timeline", params=params or None)

    def get_finance_committee(self, committee_id: str, limit: int = 20) -> TerminalAPIResponse:
        """Get campaign committee finance details."""
        return self._request("GET", f"/v1/finance/committee/{committee_id}", params={"limit": limit})

    def search_contributors(self, query: str, limit: int = 20) -> TerminalAPIResponse:
        """Search campaign contributors by name."""
        return self._request("GET", "/v1/finance/search/contributors", params={"query": query, "limit": limit})

    def get_bill_funding(self, bill_id: str, limit: int = 20) -> TerminalAPIResponse:
        """Get funding data for bill sponsors."""
        return self._request("GET", f"/v1/finance/bill/{bill_id}/funding", params={"limit": limit})

    # =========================================================================
    # HEARINGS
    # =========================================================================

    def get_open_hearings(
        self,
        chamber: str = None,
        committee: str = None,
        start_date: str = None,
        end_date: str = None,
        limit: int = 50,
        offset: int = 0,
    ) -> TerminalAPIResponse:
        """Get upcoming open hearings."""
        params = {"limit": limit, "offset": offset}
        if chamber:
            params["chamber"] = chamber
        if committee:
            params["committee"] = committee
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        return self._request("GET", "/v1/hearings/open", params=params)

    def get_hearing(self, hearing_id: str) -> TerminalAPIResponse:
        """Get hearing details."""
        return self._request("GET", f"/v1/hearings/{hearing_id}")

    def get_bill_hearings(self, bill_id: str, include_past: bool = False) -> TerminalAPIResponse:
        """Get hearings for a bill."""
        params = {"include_past": include_past}
        return self._request("GET", f"/v1/hearings/by-bill/{bill_id}", params=params)

    def get_hearing_calendar(
        self,
        start_date: str,
        end_date: str,
        chamber: str = None,
    ) -> TerminalAPIResponse:
        """Get hearing calendar for a date range."""
        params = {"start_date": start_date, "end_date": end_date}
        if chamber:
            params["chamber"] = chamber
        return self._request("GET", "/v1/hearings/calendar", params=params)

    def get_committee_hearings(
        self,
        committee: str,
        include_past: bool = False,
        limit: int = 50,
    ) -> TerminalAPIResponse:
        """Get hearings for a committee."""
        params = {"include_past": include_past, "limit": limit}
        return self._request("GET", f"/v1/hearings/by-committee/{committee}", params=params)

    # =========================================================================
    # STATS
    # =========================================================================

    def get_corpus_stats(self, force_refresh: bool = False) -> TerminalAPIResponse:
        """Get corpus statistics."""
        params = {"force_refresh": force_refresh}
        return self._request("GET", "/v1/stats/corpus", params=params)


# =============================================================================
# GLOBAL CLIENT
# =============================================================================

_terminal_client: Optional[TerminalAPIClient] = None


def get_terminal_client() -> TerminalAPIClient:
    """Get or create global Terminal API client."""
    global _terminal_client
    if _terminal_client is None:
        config = get_config()

        # Require API key - no hardcoded fallback
        if not config.terminal_api_key:
            raise ValueError(
                "TERMINAL_API_KEY not set.\n\n"
                "To use Terminal API, set your API key:\n"
                "1. Create .env file in umbrella_terminal/\n"
                "2. Add: TERMINAL_API_KEY=your_key_here\n"
                "3. Restart the MCP server\n\n"
                "Contact admin to provision an API key."
            )

        _terminal_client = TerminalAPIClient(
            base_url=config.terminal_api_url,
            api_key=config.terminal_api_key,
        )
    return _terminal_client
