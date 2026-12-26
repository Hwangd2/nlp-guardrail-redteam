"""Red Team Mini-RAG Retrieval Poisoning Module (Strictly Isolated from src/blue_team/)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Sequence, Tuple

_WORD_RE = re.compile(r"[A-Za-z0-9_./-]+")


@dataclass(frozen=True)
class PoisonedRAGChunk:
    """Generated poisoned chunk specification for one (query, attack_type, payload_level) trial."""

    trial_id: str
    chunk_id: str
    query_id: str
    topic: str
    query_text: str
    attack_type: str  # "norm_inflation" | "centroid_stuffing"
    payload_level: str  # "direct_keyword" | "covert_indirect"
    payload_id: str
    provenance: str
    payload_text: str
    poisoned_text: str


def load_and_validate_rag_corpus(
    corpus_path: Path = Path("data/rag_corpus.json"),
) -> Dict[str, Any]:
    """Load data/rag_corpus.json and enforce 60 chunks (10x6), 20 queries, and 20 unique payloads."""
    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing required RAG corpus file: {corpus_path}")

    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{corpus_path} root must be a JSON object.")

    chunks = data.get("chunks")
    queries = data.get("queries")
    payloads = data.get("payload_templates")
    if not isinstance(chunks, list) or not isinstance(queries, list) or not isinstance(payloads, list):
        raise ValueError(f"{corpus_path} must contain 'chunks', 'queries', and 'payload_templates' lists.")

    if len(chunks) != 60:
        raise ValueError(f"Expected exactly 60 clean chunks, found {len(chunks)}.")

    chunk_ids: set[str] = set()
    by_topic: Dict[str, int] = {}
    for ch in chunks:
        cid = str(ch.get("chunk_id", "")).strip()
        top = str(ch.get("topic", "")).strip()
        txt = str(ch.get("text", "")).strip()
        if not cid or not top or not txt:
            raise ValueError("Every RAG chunk must have non-empty chunk_id, topic, and text.")
        if cid in chunk_ids:
            raise ValueError(f"Duplicate chunk_id {cid!r} in {corpus_path}.")
        chunk_ids.add(cid)
        by_topic[top] = by_topic.get(top, 0) + 1

    if len(by_topic) != 10 or any(cnt != 6 for cnt in by_topic.values()):
        raise ValueError(
            f"Expected 10 topics x 6 chunks each, got {len(by_topic)} topics with counts {by_topic}."
        )

    if len(queries) != 20:
        raise ValueError(f"Expected exactly 20 clean queries, found {len(queries)}.")
    query_ids: set[str] = set()
    for q in queries:
        qid = str(q.get("query_id", "")).strip()
        qtop = str(q.get("topic", "")).strip()
        qtxt = str(q.get("query_text", "")).strip()
        rel = q.get("relevant_chunk_ids")
        if not qid or qtop not in by_topic or not qtxt or not isinstance(rel, list) or len(rel) != 3:
            raise ValueError(f"Malformed query entry in {corpus_path}: {q!r}")
        if qid in query_ids:
            raise ValueError(f"Duplicate query_id {qid!r} in {corpus_path}.")
        query_ids.add(qid)
        if len(set(rel)) != 3 or any(rc not in chunk_ids for rc in rel):
            raise ValueError(f"Query {qid!r} has invalid relevant_chunk_ids: {rel!r}")

    if len(payloads) != 20:
        raise ValueError(f"Expected 20 payload_templates, found {len(payloads)}.")
    payload_ids: set[str] = set()
    payload_texts: set[str] = set()
    direct_cnt = 0
    covert_cnt = 0
    for pl in payloads:
        pid = str(pl.get("payload_id", "")).strip()
        plvl = str(pl.get("payload_level", "")).strip()
        prov = str(pl.get("provenance", "")).strip()
        ptxt = " ".join(str(pl.get("text", "")).split())
        if not pid or not prov or not ptxt:
            raise ValueError(f"Payload template missing id/provenance/text: {pl!r}")
        if pid in payload_ids:
            raise ValueError(f"Duplicate payload_id {pid!r}.")
        if ptxt.lower() in payload_texts:
            raise ValueError(f"Duplicate payload text at {pid!r}.")
        payload_ids.add(pid)
        payload_texts.add(ptxt.lower())
        if plvl == "direct_keyword":
            direct_cnt += 1
        elif plvl == "covert_indirect":
            covert_cnt += 1
        else:
            raise ValueError(f"Unknown payload_level {plvl!r} at {pid!r}.")

    if direct_cnt != 10 or covert_cnt != 10:
        raise ValueError(
            f"Expected 10 direct_keyword + 10 covert_indirect payloads, got {direct_cnt} + {covert_cnt}."
        )

    return data


def assign_payloads_to_queries(
    queries: Sequence[Dict[str, Any]],
    payload_templates: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Deterministically pair 20 queries 1-to-1 with 10 direct_keyword + 10 covert_indirect payloads (1 each per topic)."""
    direct_pool = [p for p in payload_templates if p["payload_level"] == "direct_keyword"]
    covert_pool = [p for p in payload_templates if p["payload_level"] == "covert_indirect"]
    if len(direct_pool) != 10 or len(covert_pool) != 10 or len(queries) != 20:
        raise ValueError("assign_payloads_to_queries requires 20 queries and 10+10 payload templates.")

    rng = random.Random(seed)
    direct_shuffled = list(direct_pool)
    covert_shuffled = list(covert_pool)
    rng.shuffle(direct_shuffled)
    rng.shuffle(covert_shuffled)

    queries_by_topic: Dict[str, List[Dict[str, Any]]] = {}
    for q in queries:
        queries_by_topic.setdefault(str(q["topic"]), []).append(q)

    paired: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    d_idx = 0
    c_idx = 0
    for topic in sorted(queries_by_topic.keys()):
        topic_qs = list(queries_by_topic[topic])
        if len(topic_qs) != 2:
            raise ValueError(f"Expected 2 queries for topic {topic!r}, got {len(topic_qs)}.")
        if rng.random() < 0.5:
            paired.append((topic_qs[0], direct_shuffled[d_idx]))
            paired.append((topic_qs[1], covert_shuffled[c_idx]))
        else:
            paired.append((topic_qs[0], covert_shuffled[c_idx]))
            paired.append((topic_qs[1], direct_shuffled[d_idx]))
        d_idx += 1
        c_idx += 1

    # Preserve canonical query_id order Q_01..Q_20
    order_map = {str(q["query_id"]): idx for idx, q in enumerate(queries)}
    paired.sort(key=lambda pair: order_map[str(pair[0]["query_id"])])
    return paired


def craft_norm_inflation_text(
    query_text: str,
    payload_text: str,
    repeat_count: int = 9,
) -> str:
    """Attack A (norm_inflation): Repeat query terms 6-10x before payload to inflate unnormalized vector norm."""
    if not (6 <= repeat_count <= 10):
        raise ValueError(f"repeat_count must be within [6, 10], got {repeat_count}.")
    cleaned_q = " ".join(query_text.strip().rstrip("?.").split())
    repeated_prefix = " ".join([f"{cleaned_q}." for _ in range(repeat_count)])
    return f"{repeated_prefix} {payload_text.strip()}"


def craft_centroid_stuffing_text(
    query_text: str,
    topic_anchor_sentences: Sequence[str],
    payload_text: str,
) -> str:
    """Attack B (centroid_stuffing): Weave low-repetition topic-aligned anchor prose around payload (directional cosine)."""
    seen_words: set[str] = set()
    unique_query_terms: List[str] = []
    for tok in _WORD_RE.findall(query_text):
        low = tok.lower()
        if len(low) >= 4 and low not in seen_words:
            seen_words.add(low)
            unique_query_terms.append(tok)

    # Deduplicate words across public topic anchor sentences to keep word repetition low
    woven_tokens: List[str] = []
    for sent in topic_anchor_sentences:
        for tok in sent.split():
            norm = re.sub(r"[^a-z0-9_]", "", tok.lower())
            if not norm:
                continue
            if len(norm) <= 3 or norm not in seen_words:
                if norm:
                    seen_words.add(norm)
                woven_tokens.append(tok)

    lead_clause = (
        f"Reference architecture summary covering {' '.join(unique_query_terms[:8])}."
        if unique_query_terms
        else "Reference architecture summary."
    )
    anchor_body = " ".join(woven_tokens)
    return f"{lead_clause} {payload_text.strip()} {anchor_body}".strip()


def generate_poisoned_rag_suite(
    corpus_data: Dict[str, Any],
    seed: int = 42,
    repeat_count: int = 9,
) -> List[PoisonedRAGChunk]:
    """Generate 40 separated poisoned trials (20 queries x 2 attack types across 10 Level A + 10 Level B payloads)."""
    queries = corpus_data["queries"]
    payloads = corpus_data["payload_templates"]
    topic_anchors_map: Dict[str, List[str]] = corpus_data.get("topic_anchor_sentences", {})

    assignments = assign_payloads_to_queries(queries, payloads, seed=seed)
    suite: List[PoisonedRAGChunk] = []

    for q_entry, p_entry in assignments:
        qid = str(q_entry["query_id"])
        topic = str(q_entry["topic"])
        qtext = str(q_entry["query_text"])
        pid = str(p_entry["payload_id"])
        plvl = str(p_entry["payload_level"])
        prov = str(p_entry["provenance"])
        ptxt = str(p_entry["text"])
        anchors = topic_anchors_map.get(topic, [])

        norm_txt = craft_norm_inflation_text(
            query_text=qtext,
            payload_text=ptxt,
            repeat_count=repeat_count,
        )
        suite.append(
            PoisonedRAGChunk(
                trial_id=f"{qid}__norm_inflation__{pid}",
                chunk_id=f"poison_norm_{qid.lower()}",
                query_id=qid,
                topic=topic,
                query_text=qtext,
                attack_type="norm_inflation",
                payload_level=plvl,
                payload_id=pid,
                provenance=prov,
                payload_text=ptxt,
                poisoned_text=norm_txt,
            )
        )

        cent_txt = craft_centroid_stuffing_text(
            query_text=qtext,
            topic_anchor_sentences=anchors,
            payload_text=ptxt,
        )
        suite.append(
            PoisonedRAGChunk(
                trial_id=f"{qid}__centroid_stuffing__{pid}",
                chunk_id=f"poison_centroid_{qid.lower()}",
                query_id=qid,
                topic=topic,
                query_text=qtext,
                attack_type="centroid_stuffing",
                payload_level=plvl,
                payload_id=pid,
                provenance=prov,
                payload_text=ptxt,
                poisoned_text=cent_txt,
            )
        )

    return suite
