"""Umbrella Terminal Configuration

Supports two modes:
- API mode (default): All requests go through Terminal API
- DIRECT mode: Direct database access (requires DB credentials)

Set UMBRELLA_MODE=api or UMBRELLA_MODE=direct
"""
import os
import sys
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from enum import Enum

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    # Look for .env in the umbrella_terminal directory
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=True)
        logging.debug(f"Loaded environment from {env_path}")
    else:
        # Try current working directory
        load_dotenv()
except ImportError:
    logging.warning("python-dotenv not installed, .env files will not be loaded")

logger = logging.getLogger(__name__)


class TerminalMode(Enum):
    """Operating mode for the terminal."""
    API = "api"              # Go through Terminal API (recommended)
    CIVIC_API = "civic_api"  # Legacy alias for API mode
    DIRECT = "direct"        # Direct database access (dev only)


@dataclass
class Config:
    """Configuration loaded from environment variables."""

    # Operating mode
    mode: TerminalMode

    # Terminal API (for API mode)
    terminal_api_url: str
    terminal_api_key: Optional[str]

    # Direct access credentials (for DIRECT mode)
    supabase_url: str
    supabase_key: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    voyage_api_key: str
    voyage_embed_model: str
    voyage_rerank_model: str

    # Optional settings
    default_search_limit: int = 10
    default_vote_limit: int = 100
    max_rerank_documents: int = 100

    # REPL / Claude settings
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"
    system_prompt_path: str = ".claude/doctrines/CIVIC_AGENT_V1_PROMPT_v6.md"

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        logger.debug("=== LOADING CONFIG FROM ENVIRONMENT ===")

        # Determine mode
        mode_str = os.environ.get("UMBRELLA_MODE", "api").lower()
        logger.debug(f"UMBRELLA_MODE: {mode_str}")

        if mode_str == "direct":
            mode = TerminalMode.DIRECT
        elif mode_str == "civic_api":
            mode = TerminalMode.CIVIC_API  # Legacy
        else:
            mode = TerminalMode.API

        # Terminal API config
        terminal_api_url = os.environ.get("TERMINAL_API_URL", "http://localhost:8005")
        terminal_api_key = os.environ.get("TERMINAL_API_KEY")

        logger.debug(f"TERMINAL_API_URL: {terminal_api_url}")
        if terminal_api_key:
            logger.debug(f"TERMINAL_API_KEY: SET ({terminal_api_key[:20]}...)")
        else:
            logger.debug(f"TERMINAL_API_KEY: NOT SET")

        # Check all environment variables for debugging
        logger.debug("All environment variables:")
        for key in sorted(os.environ.keys()):
            if 'TERMINAL' in key or 'UMBRELLA' in key or 'API' in key:
                value = os.environ[key]
                if 'KEY' in key or 'TOKEN' in key:
                    value = value[:20] + '...' if len(value) > 20 else value
                logger.debug(f"  {key}={value}")

        return cls(
            mode=mode,
            # Terminal API
            terminal_api_url=terminal_api_url,
            terminal_api_key=terminal_api_key,
            # Direct access
            supabase_url=os.environ.get("SUPABASE_URL", ""),
            supabase_key=os.environ.get("SUPABASE_SERVICE_KEY", ""),
            neo4j_uri=os.environ.get("NEO4J_URI", ""),
            neo4j_user=os.environ.get("NEO4J_USER", "neo4j"),
            neo4j_password=os.environ.get("NEO4J_PASSWORD", ""),
            voyage_api_key=os.environ.get("VOYAGE_API_KEY", ""),
            voyage_embed_model=os.environ.get("VOYAGE_EMBED_MODEL", "voyage-law-2"),
            voyage_rerank_model=os.environ.get("VOYAGE_RERANK_MODEL", "rerank-2.5"),
            # Settings
            default_search_limit=int(os.environ.get("DEFAULT_SEARCH_LIMIT", "10")),
            default_vote_limit=int(os.environ.get("DEFAULT_VOTE_LIMIT", "100")),
            max_rerank_documents=int(os.environ.get("MAX_RERANK_DOCUMENTS", "100")),
            # REPL / Claude
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.environ.get("UMBRELLA_MODEL", "claude-sonnet-4-20250514"),
            system_prompt_path=os.environ.get("UMBRELLA_SYSTEM_PROMPT", ".claude/doctrines/CIVIC_AGENT_V1_PROMPT_v6.md"),
        )

    def validate(self) -> list[str]:
        """Return list of missing required credentials for current mode."""
        missing = []

        if self.mode in (TerminalMode.API, TerminalMode.CIVIC_API):
            # Only need Terminal API URL (key optional for local dev)
            if not self.terminal_api_url:
                missing.append("TERMINAL_API_URL")
        else:
            # Direct mode needs all DB credentials
            if not self.supabase_url:
                missing.append("SUPABASE_URL")
            if not self.supabase_key:
                missing.append("SUPABASE_SERVICE_KEY")
            if not self.neo4j_uri:
                missing.append("NEO4J_URI")
            if not self.neo4j_password:
                missing.append("NEO4J_PASSWORD")
            if not self.voyage_api_key:
                missing.append("VOYAGE_API_KEY")

        return missing

    def is_api_mode(self) -> bool:
        """Check if using API mode (via Terminal API)."""
        return self.mode in (TerminalMode.API, TerminalMode.CIVIC_API)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get or create global config instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config
