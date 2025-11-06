"""Data ingestion module for processing and storing business rules."""

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

from src.data_models import Rule
from src.vector_store import VectorStore
from src.config import settings

logger = logging.getLogger(__name__)


def ingest_rules(
    rules: List[Dict[str, Any]],
    vector_store: Optional[VectorStore] = None,
    batch_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Ingest a list of rule dictionaries into the vector store.
    
    Args:
        rules: List of rule dictionaries
        vector_store: Optional VectorStore instance (creates new if not provided)
        batch_size: Optional batch size for processing (defaults to config value)
    
    Returns:
        Dictionary with ingestion statistics:
        - success_count: Number of successfully ingested rules
        - failure_count: Number of failed rules
        - duplicate_count: Number of duplicate rules (based on rule_name)
        - failures: List of error messages
        - total: Total number of rules processed
    """
    if not rules:
        logger.warning("Empty rules list provided")
        return {
            "success_count": 0,
            "failure_count": 0,
            "duplicate_count": 0,
            "failures": [],
            "total": 0
        }
    
    if vector_store is None:
        vector_store = VectorStore()
    
    batch_size = batch_size or settings.BATCH_SIZE
    
    stats = {
        "success_count": 0,
        "failure_count": 0,
        "duplicate_count": 0,
        "failures": [],
        "total": len(rules)
    }
    
    # Track seen rule names to detect duplicates
    seen_rules = set()
    valid_rules = []
    rule_ids = []
    
    logger.info(f"Starting ingestion of {len(rules)} rules")
    
    # Validate and process rules
    for idx, rule_dict in enumerate(rules):
        try:
            # Validate rule using Pydantic model
            rule = Rule.from_dict(rule_dict)
            
            # Check for duplicates based on rule_name
            rule_key = rule.rule_name.lower().strip()
            if rule_key in seen_rules:
                stats["duplicate_count"] += 1
                logger.warning(f"Duplicate rule detected: {rule.rule_name}")
                continue
            
            seen_rules.add(rule_key)
            valid_rules.append(rule)
            
        except Exception as e:
            stats["failure_count"] += 1
            error_msg = f"Rule at index {idx}: {str(e)}"
            stats["failures"].append(error_msg)
            logger.error(error_msg)
    
    if not valid_rules:
        logger.warning("No valid rules to ingest")
        return stats
    
    # Process in batches
    try:
        for i in range(0, len(valid_rules), batch_size):
            batch = valid_rules[i:i + batch_size]
            _process_batch(batch, vector_store, stats)
        
        logger.info(
            f"Ingestion complete: {stats['success_count']} success, "
            f"{stats['failure_count']} failures, {stats['duplicate_count']} duplicates"
        )
    
    except Exception as e:
        logger.error(f"Error during batch processing: {e}")
        stats["failures"].append(f"Batch processing error: {str(e)}")
    
    return stats


def _process_batch(
    rules: List[Rule],
    vector_store: VectorStore,
    stats: Dict[str, Any]
) -> None:
    """Process a batch of rules and add them to the vector store."""
    documents = []
    metadatas = []
    ids = []
    
    for rule in rules:
        try:
            # Generate searchable text
            document_text = rule.to_searchable_text()
            
            # Prepare metadata
            metadata = {
                "rule_name": rule.rule_name,
                "applicable_versions": str(rule.applicable_versions),
                "mand_ind": rule.mand_ind,
                "phy_data_type": rule.phy_data_type,
                "valid_values": str(rule.valid_values) if rule.valid_values else None,
                "mand_cond": rule.mand_cond,
                "category": rule.category,
                "priority": rule.priority,
                "tags": str(rule.tags) if rule.tags else None,
            }
            
            # Remove None values from metadata
            metadata = {k: v for k, v in metadata.items() if v is not None}
            
            # Generate unique ID from rule name and version
            rule_id = f"{rule.rule_name}_{rule.applicable_versions[0]}".replace(" ", "_").replace("/", "_")
            
            documents.append(document_text)
            metadatas.append(metadata)
            ids.append(rule_id)
        
        except Exception as e:
            stats["failure_count"] += 1
            error_msg = f"Error processing rule {rule.rule_name}: {str(e)}"
            stats["failures"].append(error_msg)
            logger.error(error_msg)
            continue
    
    if not documents:
        return
    
    try:
        # Add to vector store
        vector_store.add_documents(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        stats["success_count"] += len(documents)
        logger.debug(f"Successfully added batch of {len(documents)} rules")
    
    except Exception as e:
        stats["failure_count"] += len(documents)
        error_msg = f"Error adding batch to vector store: {str(e)}"
        stats["failures"].append(error_msg)
        logger.error(error_msg)


def validate_rule(rule_dict: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Validate a single rule dictionary.
    
    Args:
        rule_dict: Rule dictionary to validate
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        Rule.from_dict(rule_dict)
        return True, None
    except Exception as e:
        return False, str(e)


def get_ingestion_stats(vector_store: Optional[VectorStore] = None) -> Dict[str, Any]:
    """
    Get statistics about ingested rules.
    
    Args:
        vector_store: Optional VectorStore instance
    
    Returns:
        Dictionary with collection statistics
    """
    if vector_store is None:
        vector_store = VectorStore()
    
    return vector_store.get_collection_info()

