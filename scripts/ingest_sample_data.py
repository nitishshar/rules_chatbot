"""Script to ingest sample rules data."""

import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion import ingest_rules
from src.config import settings


def main():
    """Ingest sample rules from JSON file."""
    sample_file = Path(__file__).parent.parent / "data" / "raw" / "sample_rules.json"
    
    if not sample_file.exists():
        print(f"Error: Sample file not found at {sample_file}")
        return
    
    print(f"Loading rules from {sample_file}...")
    with open(sample_file, 'r', encoding='utf-8') as f:
        rules = json.load(f)
    
    print(f"Found {len(rules)} rules to ingest")
    print(f"Using ChromaDB at: {settings.CHROMA_DB_PATH}")
    print(f"Collection: {settings.CHROMA_COLLECTION_NAME}")
    print("\nStarting ingestion...")
    
    result = ingest_rules(rules)
    
    print("\n" + "="*60)
    print("Ingestion Results:")
    print("="*60)
    print(f"Total rules processed: {result['total']}")
    print(f"Successfully ingested: {result['success_count']}")
    print(f"Failed: {result['failure_count']}")
    print(f"Duplicates: {result['duplicate_count']}")
    
    if result['failures']:
        print("\nFailures:")
        for failure in result['failures']:
            print(f"  - {failure}")
    
    if result['success_count'] > 0:
        print("\n✅ Ingestion completed successfully!")
    else:
        print("\n⚠️  No rules were ingested. Check the failures above.")


if __name__ == "__main__":
    main()

