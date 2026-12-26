"""Hybrid Capability Discovery Engine (Permission-First Semantic + Keyword + Reliability Ranking)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from sqlalchemy.orm import Session

from core.domain.models import ActorContext, CapabilityStatus
from infrastructure.database.models import CapabilityORM, CapabilityVersionORM
from modules.capabilities.service import CapabilityRegistryService
from modules.memory.service import MemoryService
from modules.security.service import PolicyEngine

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in tokens:
        expanded.append(tok)
        if "_" in tok:
            expanded.extend(part for part in tok.split("_") if part)
    return expanded


class HybridDiscoveryService:
    """Discovers capabilities using strict permission filtering + hybrid TF-IDF semantic + keyword ranking."""

    def __init__(self) -> None:
        self._policy = PolicyEngine()
        self._memory = MemoryService()

    def search(
        self,
        db: Session,
        actor: ActorContext,
        query: str,
        category: str | None = None,
        source_type: str | None = None,
        runtime_type: str | None = None,
        required_inputs: list[str] | None = None,
        top_k: int = 10,
        include_full_schema: bool = False,
    ) -> list[dict[str, Any]]:
        q = db.query(CapabilityORM).filter(
            CapabilityORM.tenant_id == actor.tenant_id,
            CapabilityORM.status == CapabilityStatus.ACTIVE.value,
        )
        if category:
            q = q.filter(CapabilityORM.category.startswith(category))
        if source_type:
            q = q.filter(CapabilityORM.source_type == source_type)

        caps = q.all()
        reliability_map = self._memory.get_capability_reliability_map(db, actor.tenant_id)

        # Stage 1: Hard security, permission, runtime, and schema compatibility gates
        permitted_candidates: list[tuple[CapabilityORM, CapabilityVersionORM, bool]] = []
        for cap in caps:
            ver = (
                db.query(CapabilityVersionORM)
                .filter(
                    CapabilityVersionORM.capability_id == cap.id,
                    CapabilityVersionORM.version == cap.latest_version,
                )
                .first()
            )
            if ver is None:
                continue
            if runtime_type and ver.runtime_type != runtime_type:
                continue

            manifest_dict = ver.manifest_json or {}
            decision = self._policy.evaluate(
                db=db,
                actor=actor,
                permissions=manifest_dict.get("permissions", []),
                category=cap.category,
                requires_approval_flag=manifest_dict.get("requires_approval", False),
                resource_tenant_id=cap.tenant_id,
            )
            if not decision.allowed:
                continue

            if required_inputs:
                props = (manifest_dict.get("input_schema") or {}).get("properties", {})
                if not all(k in props for k in required_inputs):
                    continue

            permitted_candidates.append((cap, ver, decision.requires_approval))

        if not permitted_candidates:
            return []

        # Stage 2: Build corpus TF-IDF vectors for hybrid semantic + keyword scoring
        query_tokens = _tokenize(query)
        docs_tokens: list[list[str]] = []
        for cap, ver, _ in permitted_candidates:
            doc_text = " ".join(
                [
                    cap.name,
                    cap.category.replace(".", " "),
                    cap.description,
                    " ".join(cap.tags_json or []),
                    ver.runtime_type,
                ]
            )
            docs_tokens.append(_tokenize(doc_text))

        # Document frequencies
        n_docs = len(docs_tokens)
        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for t in set(toks):
                df[t] += 1

        def _tfidf_vec(toks: list[str]) -> dict[str, float]:
            tf = Counter(toks)
            total = max(1, len(toks))
            vec: dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((n_docs + 1) / (df.get(term, 0) + 1)) + 1.0
                vec[term] = (count / total) * idf
            return vec

        def _cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
            if not v1 or not v2:
                return 0.0
            dot = sum(v1[k] * v2.get(k, 0.0) for k in v1)
            norm1 = math.sqrt(sum(val * val for val in v1.values()))
            norm2 = math.sqrt(sum(val * val for val in v2.values()))
            if norm1 == 0.0 or norm2 == 0.0:
                return 0.0
            return dot / (norm1 * norm2)

        q_vec = _tfidf_vec(query_tokens)
        q_set = set(query_tokens)

        scored: list[dict[str, Any]] = []
        for (cap, ver, needs_approval), toks in zip(permitted_candidates, docs_tokens):
            d_vec = _tfidf_vec(toks)
            semantic_score = _cosine(q_vec, d_vec) if query_tokens else 0.5

            if q_set:
                tok_set = set(toks)
                keyword_score = len(q_set & tok_set) / len(q_set)
                if query.strip().lower() in cap.name.lower():
                    keyword_score = min(1.0, keyword_score + 0.35)
            else:
                keyword_score = 0.5

            category_score = 0.0
            if query_tokens:
                cat_tokens = set(_tokenize(cap.category.replace(".", " ")))
                if q_set & cat_tokens:
                    category_score = len(q_set & cat_tokens) / max(1, len(cat_tokens))

            reliability, avg_latency_ms = reliability_map.get(cap.id, (0.85, 250.0))
            latency_score = 1.0 / (1.0 + (avg_latency_ms / 2000.0))

            composite = round(
                0.45 * semantic_score
                + 0.25 * keyword_score
                + 0.10 * category_score
                + 0.12 * reliability
                + 0.08 * latency_score,
                4,
            )

            item = CapabilityRegistryService.serialize_capability(cap, ver)
            if not include_full_schema:
                # Deferred loading compact payload
                item = {
                    "id": item["id"],
                    "name": item["name"],
                    "version": item["version"],
                    "source": item["source"],
                    "category": item["category"],
                    "description": item["description"],
                    "tags": item["tags"],
                    "runtime_type": ver.runtime_type,
                    "permissions": item["permissions"],
                    "requires_approval": needs_approval or item["requires_approval"],
                    "manifest_sha256": item["manifest_sha256"],
                }
            else:
                item["requires_approval"] = needs_approval or item["requires_approval"]

            item["discovery_score"] = composite
            item["score_breakdown"] = {
                "semantic": round(semantic_score, 4),
                "keyword": round(keyword_score, 4),
                "category": round(category_score, 4),
                "reliability": round(reliability, 4),
                "latency": round(latency_score, 4),
            }
            scored.append(item)

        scored.sort(key=lambda x: x["discovery_score"], reverse=True)
        return scored[:top_k]
