MATCH (c:Chunk) WHERE NOT ()-[:HAS_CHUNK]->(c)
WITH count(c) AS violations RETURN 'orphan_chunks' AS check, violations;

MATCH (e:Entity) WHERE size([l IN labels(e) WHERE l IN ['Method', 'Task', 'Dataset', 'Metric', 'Model']]) <> 1
WITH count(e) AS violations RETURN 'entity_sublabels' AS check, violations;

MATCH (c:Chunk) WHERE COUNT { (c)-[:NEXT_CHUNK]->() } > 1 OR COUNT { ()-[:NEXT_CHUNK]->(c) } > 1
WITH count(c) AS violations RETURN 'branching_next_chunk' AS check, violations;

MATCH (p:Paper) WHERE NOT (p)-[:HAS_SECTION]->()
WITH count(p) AS violations RETURN 'papers_without_section' AS check, violations;

MATCH (c:Claim) WHERE NOT (c)-[:EVIDENCED_BY]->()
WITH count(c) AS violations RETURN 'claims_without_evidence' AS check, violations;

// 7 = the uniqueness constraints in schema.cypher, so a constraint it failed to create is a violation
SHOW INDEXES YIELD state, owningConstraint
RETURN 'indexes_online' AS check,
       sum(CASE WHEN state <> 'ONLINE' THEN 1 ELSE 0 END) + (7 - count(owningConstraint)) AS violations;
