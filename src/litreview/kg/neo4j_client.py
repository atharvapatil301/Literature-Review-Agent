"""Read-only Neo4j client for the frozen knowledge graph."""

import re

_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/|&])')
_LUCENE_OPS = re.compile(r"\b(AND|OR|NOT)\b")


def escape_lucene(text: str) -> str:
    """Escape Lucene classic QueryParser special chars and boolean operators."""
    lowered = _LUCENE_OPS.sub(lambda m: m.group(1).lower(), text)
    return _LUCENE_SPECIAL.sub(r"\\\1", lowered).strip()


PAPER_SEEDS_Q = (
    "CALL db.index.fulltext.queryNodes('paper_ft', $q, {limit: $k}) YIELD node, score\n"
    "RETURN node.work_id AS work_id, node.title AS title, node.abstract AS abstract, score\n"
    "ORDER BY score DESC, work_id"
)

ENTITY_SEEDS_Q = (
    "UNWIND $names AS name\n"
    "CALL db.index.fulltext.queryNodes('entity_ft', name, {limit: 1}) YIELD node AS e\n"
    "WITH e WHERE e.df <= $max_df\n"
    "MATCH (e)-[m:MENTIONED_IN]->(p:Paper)\n"
    "RETURN p.work_id AS work_id, p.title AS title, p.abstract AS abstract,\n"
    "       max(m.score) AS score, collect(DISTINCT e.entity_id) AS via\n"
    "ORDER BY score DESC, work_id\n"
    "LIMIT $k"
)


def _expand_query(body: str) -> str:
    return (
        "UNWIND $seeds AS sid\n"
        # :Work:Paper hits the Work.work_id unique index; :Paper alone scans all 200k nodes.
        "MATCH (seed:Work:Paper {work_id: sid})\n"
        "CALL (seed) {\n"
        f"{body}\n"
        "}\n"
        "RETURN seed.work_id AS seed, c.work_id AS work_id, 'Paper' IN labels(c) AS is_paper,\n"
        "       c.title AS title, c.abstract AS abstract, c.doi AS doi, c.arxiv_id AS arxiv_id, w\n"
        "ORDER BY w DESC, seed, work_id"
    )


EXPAND_QUERIES = {
    "cites": _expand_query(
        "    MATCH (seed)-[:CITES]->(c:Work)\n"
        "    WHERE c <> seed\n"
        "    WITH DISTINCT c\n"
        "    RETURN c, 1.0 AS w\n"
        "    ORDER BY c.work_id\n"
        "    LIMIT $limit"
    ),
    "cited_by": _expand_query(
        "    MATCH (c:Paper)-[:CITES]->(seed)\n"
        "    WHERE c <> seed\n"
        "    WITH DISTINCT c\n"
        "    RETURN c, 1.0 AS w\n"
        "    ORDER BY c.work_id\n"
        "    LIMIT $limit"
    ),
    "coupled": _expand_query(
        "    MATCH (seed)-[r:COUPLED]-(c:Paper)\n"
        "    WHERE c <> seed\n"
        "    WITH c, max(CASE WHEN r.shared >= $coupled_norm THEN 1.0\n"
        "                     ELSE toFloat(r.shared) / $coupled_norm END) AS w\n"
        "    RETURN c, w\n"
        "    ORDER BY w DESC, c.work_id\n"
        "    LIMIT $limit"
    ),
    "concept": _expand_query(
        "    MATCH (seed)<-[:MENTIONED_IN]-(e:Entity)-[:MENTIONED_IN]->(c:Paper)\n"
        "    WHERE e.df > 0 AND e.df <= $max_df AND c <> seed\n"
        "    WITH c, sum(log(2.0) / log(1.0 + e.df)) AS raw_w\n"
        "    WITH c, CASE WHEN raw_w >= 1.0 THEN 1.0 ELSE raw_w END AS w\n"
        "    RETURN c, w\n"
        "    ORDER BY w DESC, c.work_id\n"
        "    LIMIT $limit"
    ),
}

SECTIONS_Q = (
    "UNWIND $ids AS wid\n"
    # :Work:Paper hits the Work.work_id unique index; :Paper alone scans all 200k nodes.
    "MATCH (p:Work:Paper {work_id: wid})-[:HAS_SECTION]->(s:Section)-[:HAS_CHUNK]->(c:Chunk)\n"
    "RETURN p.work_id AS work_id, s.section_id AS section_id, s.heading AS heading,\n"
    "       s.section_type AS section_type, c.text AS text, c.start AS start, c.end AS end\n"
    "ORDER BY work_id, start\n"
    "LIMIT $limit"
)

# Generous row cap: a paper's cleaned text is at most 16,000 chars (kg_builder
# MAX_CHARS) in chunks of up to 300 words, so real papers have far fewer chunks.
MAX_CHUNKS_PER_PAPER = 200


def _rebuild_sections(rows: list[dict]) -> dict[str, list[dict]]:
    """Chunk rows (sorted by work_id, start) -> work_id -> sections in text order.

    Section nodes store only heading and section_type, so each section's text
    and offsets come from its chunks. Chunks don't overlap and the builder's
    cleaned text has only whitespace between them (control characters and
    newlines are mapped to spaces), so filling the gaps with spaces rebuilds
    the text exactly, in the same coordinates as the chunk offsets.
    """
    by_paper: dict[str, dict[str, dict]] = {}
    for r in rows:
        sections = by_paper.setdefault(r["work_id"], {})
        sec = sections.get(r["section_id"])
        if sec is None:
            heading = (r.get("heading") or "").strip() or r.get("section_type") or "Section"
            sec = sections[r["section_id"]] = {"heading": heading, "start": r["start"],
                                               "end": r["start"], "parts": []}
        start, text = r["start"], r["text"] or ""
        if start < sec["end"]:              # defensive: never expected, chunks don't overlap
            text, start = text[sec["end"] - start:], sec["end"]
        sec["parts"].append(" " * (start - sec["end"]) + text)
        sec["end"] = start + len(text)
    out: dict[str, list[dict]] = {}
    for wid, sections in by_paper.items():
        out[wid] = sorted(({"heading": s["heading"], "text": "".join(s["parts"]),
                            "start": s["start"], "end": s["end"]} for s in sections.values()),
                          key=lambda s: s["start"])
    return out


class Neo4jKG:
    """Thin, stateless read-only wrapper around a neo4j Driver."""

    def __init__(self, driver, database: str = "neo4j"):
        self._driver = driver
        self._database = database

    @classmethod
    def connect(cls, uri: str, user: str, password: str, database: str = "neo4j") -> "Neo4jKG":
        from neo4j import GraphDatabase  # lazy so non-KG runs don't need the optional extra

        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            driver.verify_connectivity()
        except Exception:
            driver.close()
            raise
        return cls(driver, database=database)

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jKG":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _query(self, cypher: str, params: dict) -> list[dict]:
        # "r" equals RoutingControl.READ without importing neo4j at module level.
        records, _, _ = self._driver.execute_query(
            cypher, parameters_=params, routing_="r", database_=self._database,
        )
        return [dict(r) for r in records]

    def paper_seeds(self, keywords: str, k: int) -> list[dict]:
        q = escape_lucene(keywords)
        if not q or k <= 0:
            return []
        return self._query(PAPER_SEEDS_Q, {"q": q, "k": k})

    def entity_seeds(self, names: list[str], max_df: int, k: int) -> list[dict]:
        escaped = [e for n in names if (e := escape_lucene(n))]
        if not escaped or k <= 0:
            return []
        return self._query(ENTITY_SEEDS_Q, {"names": escaped, "max_df": max_df, "k": k})

    def expand(
        self,
        seed_ids: list[str],
        edge_type: str,
        limit: int,
        *,
        coupled_norm: int = 5,
        max_df: int = 500,
    ) -> list[dict]:
        if edge_type not in EXPAND_QUERIES:
            raise ValueError(f"Unknown edge_type: {edge_type!r}")
        if not seed_ids or limit <= 0:
            return []
        return self._query(
            EXPAND_QUERIES[edge_type],
            {"seeds": list(seed_ids), "limit": limit, "coupled_norm": coupled_norm, "max_df": max_df},
        )

    def sections(self, paper_ids: list[str]) -> dict[str, list[dict]]:
        """Full text of KG papers: work_id -> [{heading, text, start, end}] in text order.

        One query for all ids. Papers without chunks are absent from the result.
        """
        ids = list(dict.fromkeys(paper_ids))
        if not ids:
            return {}
        rows = self._query(SECTIONS_Q, {"ids": ids, "limit": len(ids) * MAX_CHUNKS_PER_PAPER})
        return _rebuild_sections(rows)
