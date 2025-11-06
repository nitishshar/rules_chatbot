"""Search and retrieval logic for business rules."""

import logging
from typing import List, Dict, Any, Optional

from src.data_models import Rule, RetrievalResult
from src.vector_store import VectorStore
from src.config import settings

logger = logging.getLogger(__name__)


def search_rules(
    query: str,
    filters: Optional[Dict[str, Any]] = None,
    top_k: Optional[int] = None,
    vector_store: Optional[VectorStore] = None,
    score_threshold: Optional[float] = None
) -> List[RetrievalResult]:
    """
    Search for rules using semantic search with optional metadata filtering.
    
    Args:
        query: Search query text
        filters: Optional metadata filters (e.g., {"mand_ind": "Y", "phy_data_type": "VARCHAR"})
        top_k: Number of results to return (defaults to config value)
        vector_store: Optional VectorStore instance
        score_threshold: Minimum relevance score (0-1, defaults to config value)
    
    Returns:
        List of RetrievalResult objects sorted by relevance score (descending)
    """
    if not query or not query.strip():
        logger.warning("Empty query provided")
        return []
    
    query = query.strip()
    
    # Validate query length
    if len(query) > settings.MAX_QUERY_LENGTH:
        raise ValueError(f"Query exceeds maximum length of {settings.MAX_QUERY_LENGTH} characters")
    
    if vector_store is None:
        vector_store = VectorStore()
    
    top_k = top_k or settings.RETRIEVAL_TOP_K
    score_threshold = score_threshold if score_threshold is not None else settings.RETRIEVAL_SCORE_THRESHOLD
    
    try:
        # Prepare metadata filters
        where_clause = None
        if filters:
            where_clause = {}
            for key, value in filters.items():
                if value is not None:
                    where_clause[key] = str(value) if not isinstance(value, (str, int, float, bool)) else value
        
        # Perform semantic search
        results = vector_store.query(
            query_texts=[query],
            n_results=top_k,
            where=where_clause
        )
        
        # Parse results
        retrieval_results = []
        
        if not results.get("ids") or not results["ids"][0]:
            logger.info("No results found for query")
            return []
        
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if results.get("distances") else [1.0] * len(ids)
        
        # Convert distances to similarity scores (ChromaDB uses cosine distance)
        # Similarity = 1 - distance (for normalized embeddings)
        for i in range(len(ids)):
            distance = distances[i] if i < len(distances) else 1.0
            score = max(0.0, min(1.0, 1.0 - distance))
            
            # Filter by score threshold
            if score < score_threshold:
                continue
            
            try:
                # Reconstruct rule from metadata and document
                rule = _reconstruct_rule_from_result(
                    document=documents[i],
                    metadata=metadatas[i],
                    rule_id=ids[i]
                )
                
                retrieval_results.append(
                    RetrievalResult(
                        rule=rule,
                        score=score,
                        retrieval_method="semantic_search"
                    )
                )
            
            except Exception as e:
                logger.error(f"Error reconstructing rule from result {ids[i]}: {e}")
                continue
        
        # Sort by score (descending)
        retrieval_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"Retrieved {len(retrieval_results)} rules for query: {query[:50]}...")
        return retrieval_results
    
    except Exception as e:
        logger.error(f"Error during rule search: {e}")
        raise RuntimeError(f"Failed to search rules: {e}") from e


def _reconstruct_rule_from_result(
    document: str,
    metadata: Dict[str, Any],
    rule_id: str
) -> Rule:
    """Reconstruct a Rule object from ChromaDB result."""
    try:
        # Extract rule data from metadata
        rule_data = {
            "rule_name": metadata.get("rule_name", "Unknown"),
            "rule_text": document.split("Description: ", 1)[1].split("Valid values:")[0].strip() if "Description: " in document else document,
            "applicable_versions": _parse_versions(metadata.get("applicable_versions", "[]")),
            "mand_ind": metadata.get("mand_ind", "N"),
            "phy_data_type": metadata.get("phy_data_type", "VARCHAR"),
            "response": {"sql": _extract_sql_from_document(document)},
            "valid_values": _parse_list(metadata.get("valid_values")),
            "mand_cond": metadata.get("mand_cond"),
            "category": metadata.get("category"),
            "priority": metadata.get("priority"),
            "tags": _parse_list(metadata.get("tags"))
        }
        
        # Clean up rule_text - remove prefix if present
        if rule_data["rule_text"].startswith("Rule:"):
            parts = rule_data["rule_text"].split("Description:", 1)
            if len(parts) > 1:
                rule_data["rule_text"] = parts[1].split("Valid values:")[0].split("Condition:")[0].split("Category:")[0].split("Tags:")[0].split("SQL:")[0].strip()
        
        return Rule.from_dict(rule_data)
    
    except Exception as e:
        logger.error(f"Error reconstructing rule: {e}")
        # Return a minimal valid rule
        return Rule(
            rule_name=metadata.get("rule_name", "Unknown"),
            rule_text=document,
            applicable_versions=_parse_versions(metadata.get("applicable_versions", "['v1']")),
            mand_ind=metadata.get("mand_ind", "N"),
            phy_data_type=metadata.get("phy_data_type", "VARCHAR"),
            response={"sql": ""}
        )


def _parse_versions(versions_str: str) -> List[str]:
    """Parse versions string to list."""
    if not versions_str:
        return ["v1"]
    
    # Handle string representation of list
    if isinstance(versions_str, str):
        # Remove brackets and quotes
        versions_str = versions_str.strip("[]'\"")
        if "," in versions_str:
            return [v.strip().strip("'\"") for v in versions_str.split(",")]
        elif versions_str:
            return [versions_str.strip()]
    
    return ["v1"]


def _parse_list(list_str: Optional[str]) -> Optional[List[str]]:
    """Parse list string to list."""
    if not list_str:
        return None
    
    if isinstance(list_str, list):
        return list_str
    
    # Handle string representation
    list_str = list_str.strip("[]'\"")
    if "," in list_str:
        return [item.strip().strip("'\"") for item in list_str.split(",")]
    elif list_str:
        return [list_str.strip()]
    
    return None


def _extract_sql_from_document(document: str) -> str:
    """Extract SQL from document text."""
    if "SQL:" in document:
        sql_part = document.split("SQL:")[1].strip()
        # Remove any trailing metadata
        sql_part = sql_part.split("Tags:")[0].split("Category:")[0].strip()
        return sql_part
    return ""


def hybrid_search(
    query: str,
    filters: Optional[Dict[str, Any]] = None,
    top_k: Optional[int] = None,
    vector_store: Optional[VectorStore] = None
) -> List[RetrievalResult]:
    """
    Perform hybrid search combining semantic and keyword matching.
    
    Args:
        query: Search query text
        filters: Optional metadata filters
        top_k: Number of results to return
        vector_store: Optional VectorStore instance
    
    Returns:
        List of RetrievalResult objects
    """
    # For now, use semantic search as base
    # Can be enhanced with keyword matching and re-ranking
    results = search_rules(query, filters, top_k, vector_store)
    
    # Additional keyword-based filtering if needed
    if settings.RETRIEVAL_USE_HYBRID:
        # Boost scores for exact keyword matches in rule_name
        query_lower = query.lower()
        for result in results:
            if query_lower in result.rule.rule_name.lower():
                result.score = min(1.0, result.score + 0.1)
        
        # Re-sort after boosting
        results.sort(key=lambda x: x.score, reverse=True)
    
    return results

