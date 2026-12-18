"""Who may see which document, and who may restore which pseudonymized value.

Two checks, at two different points of the pipeline:
  1. Document access (before the prompt is built): chunks the user is not allowed to read
     are dropped, so they never reach the LLM at all.
  2. Restore access (after the answer comes back): a pseudonym token such as
     [CUST03_CARD] is turned back into the real value only if the user's role allows it
     for that customer. Every decision is written to the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# classification levels, low to high
LEVELS = {"public": 0, "internal": 1, "confidential": 2}


@dataclass(frozen=True)
class User:
    user_id: str
    role: str  # "agent" | "analyst" | "privacy_officer"
    branch: str | None = None  # agents belong to one branch


@dataclass
class DocMeta:
    source_uri: str
    classification: str = "internal"
    branch: str | None = None  # None = shared by every branch


@dataclass
class EntityMeta:
    entity: int
    customer_id: str
    branch: str


@dataclass
class RolePolicy:
    max_level: str
    own_branch_docs_only: bool
    restore: str  # "none" | "own_branch" | "all_with_purpose"


DEFAULT_ROLES: dict[str, RolePolicy] = {
    # front-line agent: reads own branch only, restores own-branch customers only
    "agent": RolePolicy(max_level="confidential", own_branch_docs_only=True, restore="own_branch"),
    # analyst: reads every branch for statistics, never sees real values
    "analyst": RolePolicy(max_level="confidential", own_branch_docs_only=False, restore="none"),
    # privacy officer: may restore anything, but only with a written purpose (logged)
    "privacy_officer": RolePolicy(max_level="confidential", own_branch_docs_only=False, restore="all_with_purpose"),
}


@dataclass
class AccessPolicy:
    docs: dict[str, DocMeta] = field(default_factory=dict)
    entities: dict[int, EntityMeta] = field(default_factory=dict)
    roles: dict[str, RolePolicy] = field(default_factory=lambda: dict(DEFAULT_ROLES))

    # ---- 1. document access -------------------------------------------------------
    def can_read_doc(self, user: User, source_uri: str) -> tuple[bool, str]:
        rp = self.roles.get(user.role)
        if rp is None:
            return False, f"unknown role {user.role}"
        meta = self.docs.get(source_uri)
        if meta is None:
            return False, "document has no access metadata (deny by default)"
        if LEVELS[meta.classification] > LEVELS[rp.max_level]:
            return False, f"classification {meta.classification} above role limit"
        if rp.own_branch_docs_only and meta.branch is not None and meta.branch != user.branch:
            return False, f"document of branch {meta.branch}, user branch {user.branch}"
        return True, "ok"

    def filter_chunks(self, user: User, chunks: list[dict]) -> tuple[list[dict], list[dict]]:
        allowed, dropped = [], []
        for c in chunks:
            ok, why = self.can_read_doc(user, c["source_uri"])
            (allowed if ok else dropped).append({**c, "_access": why} if not ok else c)
        return allowed, dropped

    # ---- 2. restore access --------------------------------------------------------
    def can_restore(self, user: User, entity: int, purpose: str | None = None) -> tuple[bool, str]:
        rp = self.roles.get(user.role)
        if rp is None:
            return False, f"unknown role {user.role}"
        if rp.restore == "none":
            return False, "role may not restore personal data"
        em = self.entities.get(entity)
        if em is None:
            return False, "token has no owner record (deny by default)"
        if rp.restore == "own_branch":
            if em.branch != user.branch:
                return False, f"customer of branch {em.branch}, user branch {user.branch}"
            return True, "own-branch customer"
        if rp.restore == "all_with_purpose":
            if not purpose or len(purpose.strip()) < 5:
                return False, "purpose is required for this role"
            return True, "purpose recorded"
        return False, "no rule matched (deny by default)"
