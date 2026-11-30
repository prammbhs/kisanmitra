#!/bin/bash
# ==============================================================================
# Nagios Custom Plugin: check_chroma_collections.sh
# Verifies that FastAPI /health responds, and that the kcc_docs collection has
# indexed documents (> min_threshold).
# ==============================================================================

HOST="${1:-kisanmitra-rag}"
PORT="${2:-8080}"
MIN_DOCS="${3:-1000000}"

HEALTH_URL="http://${HOST}:${PORT}/health"

RESPONSE=$(curl -s -m 5 "$HEALTH_URL" 2>/dev/null)

if [ -z "$RESPONSE" ]; then
    echo "CRITICAL - Cannot connect to FastAPI health endpoint at ${HEALTH_URL}"
    exit 2
fi

STATUS=$(echo "$RESPONSE" | grep -o '"status"[ ]*:[ ]*"[^"]*"' | cut -d'"' -f4)

if [ "$STATUS" != "ok" ]; then
    echo "CRITICAL - FastAPI health status is not ok (Response: $RESPONSE)"
    exit 2
fi

# Extract kcc_docs count
COUNT=$(echo "$RESPONSE" | grep -o '"kcc_docs"[ ]*:[ ]*[0-9]*' | tr -dc '0-9')

if [ -z "$COUNT" ]; then
    echo "WARNING - kcc_docs collection not found in /health response"
    exit 1
fi

if [ "$COUNT" -lt "$MIN_DOCS" ]; then
    echo "WARNING - kcc_docs record count ($COUNT) is below threshold ($MIN_DOCS) | kcc_docs_count=$COUNT;$MIN_DOCS"
    exit 1
fi

echo "OK - ChromaDB vectorstore online with $COUNT kcc_docs records | kcc_docs_count=$COUNT;$MIN_DOCS"
exit 0
