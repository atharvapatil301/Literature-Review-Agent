#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
if [ -z "${NEO4J_PASSWORD:-}" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${NEO4J_PASSWORD:?set NEO4J_PASSWORD (8+ characters), e.g. in .env}"
export NEO4J_PASSWORD
IMAGE=neo4j:5.26
RUN_AS="$(id -u):$(id -g)"

docker rm -f kg >/dev/null 2>&1 || true
mkdir -p neo4j/data neo4j/logs
docker run --rm --user "$RUN_AS" -v "$PWD/neo4j/data:/data" -v "$PWD/neo4j/logs:/logs" -v "$PWD/out:/import:ro" \
  "$IMAGE" neo4j-admin database import full neo4j --overwrite-destination=true --bad-tolerance=0 \
  --nodes=Work:Paper=/import/papers.csv.gz \
  --nodes=Work:ExternalWork=/import/external_works.csv.gz \
  --nodes=Author=/import/authors.csv.gz \
  --nodes=Section=/import/sections.csv.gz \
  --nodes=Chunk=/import/chunks.csv.gz \
  --nodes=/import/entities.csv.gz \
  --nodes=Claim=/import/claims.csv.gz \
  --nodes=Theme=/import/themes.csv.gz \
  --relationships=AUTHORED=/import/authored.csv.gz \
  --relationships=CITES=/import/cites.csv.gz \
  --relationships=COUPLED=/import/coupled.csv.gz \
  --relationships=HAS_SECTION=/import/has_section.csv.gz \
  --relationships=HAS_CHUNK=/import/has_chunk.csv.gz \
  --relationships=NEXT_CHUNK=/import/next_chunk.csv.gz \
  --relationships=MENTIONED_IN=/import/mentioned_in.csv.gz \
  --relationships=MENTIONS=/import/mentions.csv.gz \
  --relationships=/import/entity_rels.csv.gz \
  --relationships=CO_MENTIONED=/import/co_mentioned.csv.gz \
  --relationships=MAKES=/import/makes.csv.gz \
  --relationships=EVIDENCED_BY=/import/evidenced_by.csv.gz \
  --relationships=ABOUT=/import/about.csv.gz \
  --relationships=IN_THEME=/import/in_theme.csv.gz \
  --relationships=PARENT_OF=/import/parent_of.csv.gz

docker run -d --name kg --user "$RUN_AS" -p 7474:7474 -p 7687:7687 \
  -v "$PWD/neo4j/data:/data" -v "$PWD/neo4j/logs:/logs" -v "$PWD:/work:ro" \
  -e NEO4J_AUTH="neo4j/$NEO4J_PASSWORD" \
  -e NEO4J_server_memory_heap_max__size="${NEO4J_HEAP:-1G}" \
  -e NEO4J_server_memory_pagecache_size="${NEO4J_PAGECACHE:-512M}" \
  "$IMAGE" >/dev/null

cypher() { docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell "$@"; }
for _ in $(seq 90); do
  cypher "RETURN 1" >/dev/null 2>&1 && break
  sleep 2
done
cypher "RETURN 1" >/dev/null || { docker logs --tail 40 kg >&2; echo "Neo4j did not start" >&2; exit 1; }
cypher -f /work/schema.cypher
echo "graph ready: http://localhost:7474 (user neo4j)"
