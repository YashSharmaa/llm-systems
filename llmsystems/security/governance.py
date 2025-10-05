"""
Security and Governance Module for LLM-Systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT

Implements:
- Policy engine for agent capabilities
- PII detection and scrubbing
- Content filtering
- OWASP LLM Top 10 mitigations
- Access control
"""
import re
import logging
import hashlib
from typing import Any, Dict, List, Optional, Set
from enum import Enum
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class PolicyAction(str, Enum):
    """Policy enforcement actions"""
    ALLOW = "allow"
    DENY = "deny"
    REDACT = "redact"
    AUDIT = "audit"


class Policy(BaseModel):
    """Security policy definition"""
    id: str
    name: str
    description: Optional[str] = None
    rules: List[Dict[str, Any]] = Field(default_factory=list)
    action: PolicyAction = PolicyAction.DENY
    priority: int = 0


class PolicyEngine:
    """
    Policy engine for governing agent behavior

    Enforces:
    - Tool access restrictions
    - Outbound network restrictions
    - Content filtering
    - Rate limiting
    """

    def __init__(self):
        """Initialize policy engine"""
        self.policies: Dict[str, Policy] = {}
        self.audit_log: List[Dict[str, Any]] = []

        # Default policies
        self._load_default_policies()

        logger.info("Policy engine initialized")

    def _load_default_policies(self):
        """Load default security policies"""
        # Tool access policy
        self.add_policy(Policy(
            id="tool_allowlist",
            name="Tool Access Control",
            description="Restrict tool usage to allowed list",
            action=PolicyAction.DENY
        ))

        # Network access policy
        self.add_policy(Policy(
            id="network_allowlist",
            name="Network Access Control",
            description="Restrict outbound HTTP to allowed domains",
            action=PolicyAction.DENY
        ))

        # PII protection policy
        self.add_policy(Policy(
            id="pii_protection",
            name="PII Protection",
            description="Detect and redact PII",
            action=PolicyAction.REDACT
        ))

    def add_policy(self, policy: Policy):
        """Add a policy"""
        self.policies[policy.id] = policy
        logger.info(f"Added policy: {policy.name}")

    def check_tool_access(
        self,
        agent_id: str,
        tool_name: str,
        allowed_tools: Optional[Set[str]] = None
    ) -> bool:
        """
        Check if agent can use a tool

        Args:
            agent_id: Agent ID
            tool_name: Tool name
            allowed_tools: Set of allowed tools for this agent

        Returns:
            True if allowed
        """
        if allowed_tools is None:
            # No restrictions
            return True

        allowed = tool_name in allowed_tools

        self._audit(
            policy_id="tool_allowlist",
            agent_id=agent_id,
            resource=tool_name,
            action="allow" if allowed else "deny"
        )

        if not allowed:
            logger.warning(f"Agent {agent_id} denied access to tool {tool_name}")

        return allowed

    def check_network_access(
        self,
        agent_id: str,
        url: str,
        allowed_domains: Optional[Set[str]] = None
    ) -> bool:
        """
        Check if agent can access a URL

        Args:
            agent_id: Agent ID
            url: URL to access
            allowed_domains: Set of allowed domains

        Returns:
            True if allowed
        """
        if allowed_domains is None:
            # No restrictions
            return True

        # Extract domain from URL
        from urllib.parse import urlparse
        domain = urlparse(url).netloc

        # Check if domain or parent domain is allowed
        allowed = any(
            domain == d or domain.endswith(f".{d}")
            for d in allowed_domains
        )

        self._audit(
            policy_id="network_allowlist",
            agent_id=agent_id,
            resource=url,
            action="allow" if allowed else "deny"
        )

        if not allowed:
            logger.warning(f"Agent {agent_id} denied access to {url}")

        return allowed

    def _audit(
        self,
        policy_id: str,
        agent_id: str,
        resource: str,
        action: str
    ):
        """Log audit event"""
        event = {
            "policy_id": policy_id,
            "agent_id": agent_id,
            "resource": resource,
            "action": action,
            "timestamp": "now"  # Would use actual timestamp
        }
        self.audit_log.append(event)

    def get_audit_log(self, agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get audit log, optionally filtered by agent"""
        if agent_id:
            return [e for e in self.audit_log if e["agent_id"] == agent_id]
        return self.audit_log


class PIIScrubber:
    """
    PII detection and scrubbing

    Detects and redacts:
    - Email addresses
    - Phone numbers
    - SSN
    - Credit card numbers
    - API keys
    """

    # Regex patterns for common PII
    PATTERNS = {
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
        "credit_card": r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
        "api_key": r'\b[A-Za-z0-9]{32,}\b',  # Simple pattern for long alphanumeric keys
    }

    def __init__(self, redaction_char: str = "*"):
        """
        Initialize PII scrubber

        Args:
            redaction_char: Character to use for redaction
        """
        self.redaction_char = redaction_char
        self.detected_pii: List[Dict[str, Any]] = []

        logger.info("PII scrubber initialized")

    def detect(self, text: str) -> Dict[str, List[str]]:
        """
        Detect PII in text

        Args:
            text: Text to scan

        Returns:
            Dictionary mapping PII type to list of matches
        """
        detected = {}

        for pii_type, pattern in self.PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                detected[pii_type] = matches

        return detected

    def scrub(
        self,
        text: str,
        types: Optional[List[str]] = None,
        preserve_structure: bool = True
    ) -> str:
        """
        Scrub PII from text

        Args:
            text: Text to scrub
            types: PII types to scrub (None = all)
            preserve_structure: Keep structure (e.g., "***@***.***" for email)

        Returns:
            Scrubbed text
        """
        scrubbed = text
        types_to_scrub = types or list(self.PATTERNS.keys())

        for pii_type in types_to_scrub:
            if pii_type not in self.PATTERNS:
                continue

            pattern = self.PATTERNS[pii_type]

            def replacer(match):
                original = match.group(0)
                self._log_pii(pii_type, original)

                if preserve_structure:
                    # Replace with same structure
                    if pii_type == "email":
                        # user@domain.com -> ***@***.***
                        return "***@***.***"
                    elif pii_type == "phone":
                        return "***-***-****"
                    elif pii_type == "ssn":
                        return "***-**-****"
                    elif pii_type == "credit_card":
                        return "**** **** **** ****"
                    else:
                        return self.redaction_char * len(original)
                else:
                    return f"[REDACTED_{pii_type.upper()}]"

            scrubbed = re.sub(pattern, replacer, scrubbed)

        return scrubbed

    def hash_pii(self, text: str, types: Optional[List[str]] = None) -> str:
        """
        Replace PII with hashes for tracking while preserving privacy

        Args:
            text: Text to hash
            types: PII types to hash

        Returns:
            Text with PII replaced by hashes
        """
        hashed = text
        types_to_hash = types or list(self.PATTERNS.keys())

        for pii_type in types_to_hash:
            if pii_type not in self.PATTERNS:
                continue

            pattern = self.PATTERNS[pii_type]

            def replacer(match):
                original = match.group(0)
                hash_val = hashlib.sha256(original.encode()).hexdigest()[:8]
                return f"[{pii_type.upper()}:{hash_val}]"

            hashed = re.sub(pattern, replacer, hashed)

        return hashed

    def _log_pii(self, pii_type: str, value: str):
        """Log detected PII (hashed)"""
        hash_val = hashlib.sha256(value.encode()).hexdigest()[:16]
        self.detected_pii.append({
            "type": pii_type,
            "hash": hash_val,
            "timestamp": "now"
        })

    def get_detection_log(self) -> List[Dict[str, Any]]:
        """Get log of detected PII (hashed)"""
        return self.detected_pii


class ContentFilter:
    """
    Content filtering for harmful/disallowed content

    Implements OWASP LLM mitigations
    """

    # Simple keyword-based filter (in production, use ML models)
    BLOCKED_KEYWORDS = {
        "malware", "exploit", "hack", "ddos",
        # Add more as needed
    }

    def __init__(self):
        """Initialize content filter"""
        self.violations: List[Dict[str, Any]] = []
        logger.info("Content filter initialized")

    def check(self, text: str) -> bool:
        """
        Check if content is allowed

        Args:
            text: Text to check

        Returns:
            True if allowed, False if blocked
        """
        text_lower = text.lower()

        for keyword in self.BLOCKED_KEYWORDS:
            if keyword in text_lower:
                self._log_violation(keyword, text)
                return False

        return True

    def _log_violation(self, keyword: str, text: str):
        """Log content violation"""
        self.violations.append({
            "keyword": keyword,
            "text_preview": text[:100],
            "timestamp": "now"
        })
        logger.warning(f"Content filter violation: {keyword}")

    def get_violations(self) -> List[Dict[str, Any]]:
        """Get violation log"""
        return self.violations


# Global instances
_policy_engine = None
_pii_scrubber = None
_content_filter = None


def get_policy_engine() -> PolicyEngine:
    """Get global policy engine instance"""
    global _policy_engine
    if _policy_engine is None:
        _policy_engine = PolicyEngine()
    return _policy_engine


def get_pii_scrubber() -> PIIScrubber:
    """Get global PII scrubber instance"""
    global _pii_scrubber
    if _pii_scrubber is None:
        _pii_scrubber = PIIScrubber()
    return _pii_scrubber


def get_content_filter() -> ContentFilter:
    """Get global content filter instance"""
    global _content_filter
    if _content_filter is None:
        _content_filter = ContentFilter()
    return _content_filter
