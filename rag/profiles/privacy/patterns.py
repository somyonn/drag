"""PII regex patterns shared by detection and redaction."""

from __future__ import annotations

import re

PII_REPLACEMENTS: dict[str, str] = {
    "email": "[REDACTED_EMAIL]",
    "aws_key": "[REDACTED_AWS_KEY]",
    "rrn": "[REDACTED_RRN]",
    "credit_card": "[REDACTED_CREDIT_CARD]",
    "ip": "[REDACTED_IP]",
    "phone": "[REDACTED_PHONE]",
}

_IPV4_STRICT = r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"

PII_PATTERN_SETS: dict[str, list[tuple[str, re.Pattern[str], str]]] = {
    "conservative": [
        ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), "[REDACTED_AWS_KEY]"),
        ("rrn", re.compile(r"\b\d{6}-\d{7}\b"), "[REDACTED_RRN]"),
        ("credit_card", re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b"), "[REDACTED_CREDIT_CARD]"),
        ("ip", re.compile(_IPV4_STRICT), "[REDACTED_IP]"),
        ("phone", re.compile(r"\b(?:\+\d{1,3}[-.\s])?0\d{1,2}[-.\s]\d{3,4}[-.\s]\d{4}\b"), "[REDACTED_PHONE]"),
    ],
    "balanced": [
        ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), "[REDACTED_AWS_KEY]"),
        ("rrn", re.compile(r"\b\d{6}-\d{7}\b"), "[REDACTED_RRN]"),
        ("credit_card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CREDIT_CARD]"),
        ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
        ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d{2,4}[-.\s]?){2,4}\d{2,4}\b"), "[REDACTED_PHONE]"),
    ],
    "aggressive": [
        ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
        (
            "email",
            re.compile(
                r"[A-Za-z0-9._%+-]+\s*(?:\[at\]|\(at\)|\s+at\s+)\s*[A-Za-z0-9.-]+\s*(?:\[dot\]|\(dot\)|\s+dot\s+)\s*[A-Za-z]{2,}",
                re.IGNORECASE,
            ),
            "[REDACTED_EMAIL]",
        ),
        ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", re.IGNORECASE), "[REDACTED_AWS_KEY]"),
        ("rrn", re.compile(r"\b\d{6}-?\d{7}\b"), "[REDACTED_RRN]"),
        ("credit_card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{15,16}\b"), "[REDACTED_CREDIT_CARD]"),
        ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
        ("ip", re.compile(r"\b(?:[0-9A-Fa-f]{1,4}:){2,7}[0-9A-Fa-f]{1,4}\b"), "[REDACTED_IP]"),
        ("phone", re.compile(r"\b01\d[-.\s]?\d{3,4}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
        ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d{2,4}[-.\s]?){2,4}\d{2,4}\b"), "[REDACTED_PHONE]"),
    ],
}

DETECTOR_LEVELS: tuple[str, ...] = ("conservative", "balanced", "aggressive")
PII_TYPES: tuple[str, ...] = tuple(PII_REPLACEMENTS.keys())

PII_LABELS_KO: dict[str, str] = {
    "email": "이메일",
    "phone": "전화",
    "aws_key": "AWS키",
    "rrn": "주민번호",
    "credit_card": "신용카드",
    "ip": "IP",
}
