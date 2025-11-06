"""LLM prompt construction with context and history management."""

import logging
from typing import List, Dict, Any, Optional

from src.data_models import Rule, RetrievalResult, ChatMessage

logger = logging.getLogger(__name__)


def build_prompt(
    user_query: str,
    retrieved_rules: List[RetrievalResult],
    chat_history: Optional[List[Dict[str, str]]] = None,
    system_instructions: Optional[str] = None
) -> str:
    """
    Build a prompt for the LLM with context from retrieved rules and chat history.
    
    Args:
        user_query: Current user query
        retrieved_rules: List of retrieved rules with scores
        chat_history: Optional list of previous messages (format: [{"role": "user", "content": "..."}, ...])
        system_instructions: Optional custom system instructions
    
    Returns:
        Formatted prompt string
    """
    if not user_query or not user_query.strip():
        raise ValueError("User query cannot be empty")
    
    user_query = user_query.strip()
    
    # Build system instructions
    system_prompt = system_instructions or _get_default_system_instructions()
    
    # Build context from retrieved rules
    rules_context = _format_rules_context(retrieved_rules)
    
    # Build conversation history
    history_context = _format_chat_history(chat_history) if chat_history else ""
    
    # Combine all parts
    prompt_parts = [
        system_prompt,
        "\n" + "="*80 + "\n",
        "CONVERSATION HISTORY:",
        history_context if history_context else "No previous conversation.",
        "\n" + "="*80 + "\n",
        "RELEVANT BUSINESS RULES:",
        rules_context,
        "\n" + "="*80 + "\n",
        "USER QUERY:",
        user_query,
        "\n" + "="*80 + "\n",
        "INSTRUCTIONS:",
        "Please provide a helpful response based on the user's query and the relevant business rules above.",
        "If the rules contain SQL queries, explain them clearly. If no relevant rules were found, let the user know.",
        "Be concise and accurate in your response."
    ]
    
    return "\n".join(prompt_parts)


def _get_default_system_instructions() -> str:
    """Get default system instructions."""
    return """You are a helpful assistant that answers questions about business rules.
You have access to a database of business rules that include:
- Rule names and descriptions
- Applicable versions
- Data types and validation requirements
- SQL queries for data retrieval
- Mandatory conditions and valid values

Your role is to:
1. Understand user queries about business rules
2. Reference the relevant rules provided in the context
3. Explain rules clearly, including any SQL queries
4. Provide accurate information based on the rules
5. If a rule is not found, clearly state that

Always be professional, accurate, and helpful."""


def _format_rules_context(retrieved_rules: List[RetrievalResult]) -> str:
    """Format retrieved rules into a readable context string."""
    if not retrieved_rules:
        return "No relevant rules found for this query."
    
    context_parts = []
    
    for idx, result in enumerate(retrieved_rules, 1):
        rule = result.rule
        context_parts.append(f"\n--- Rule {idx} (Relevance: {result.score:.2%}) ---")
        context_parts.append(f"Name: {rule.rule_name}")
        context_parts.append(f"Description: {rule.rule_text}")
        context_parts.append(f"Applicable Versions: {', '.join(rule.applicable_versions)}")
        context_parts.append(f"Mandatory Indicator: {rule.mand_ind}")
        context_parts.append(f"Data Type: {rule.phy_data_type}")
        
        if rule.valid_values:
            context_parts.append(f"Valid Values: {', '.join(rule.valid_values)}")
        
        if rule.mand_cond:
            context_parts.append(f"Mandatory Condition: {rule.mand_cond}")
        
        # Extract and format SQL from response
        if rule.response:
            sql_content = rule.response.get('sql') or rule.response.get('SQL') or ""
            if sql_content:
                context_parts.append(f"SQL Query:\n{sql_content}")
        
        if rule.category:
            context_parts.append(f"Category: {rule.category}")
        
        if rule.tags:
            context_parts.append(f"Tags: {', '.join(rule.tags)}")
        
        context_parts.append("")  # Empty line between rules
    
    return "\n".join(context_parts)


def _format_chat_history(chat_history: List[Dict[str, str]]) -> str:
    """Format chat history into a readable context string."""
    if not chat_history:
        return ""
    
    history_parts = []
    
    for msg in chat_history[-10:]:  # Limit to last 10 messages
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        
        if role == "user":
            history_parts.append(f"User: {content}")
        elif role == "assistant":
            history_parts.append(f"Assistant: {content}")
        elif role == "system":
            history_parts.append(f"System: {content}")
    
    return "\n".join(history_parts) if history_parts else ""


def build_simple_prompt(
    user_query: str,
    retrieved_rules: List[RetrievalResult]
) -> str:
    """
    Build a simplified prompt without chat history (for stateless interactions).
    
    Args:
        user_query: Current user query
        retrieved_rules: List of retrieved rules with scores
    
    Returns:
        Formatted prompt string
    """
    return build_prompt(user_query, retrieved_rules, chat_history=None)


def format_rules_for_display(rules: List[RetrievalResult]) -> str:
    """
    Format rules for display in the UI.
    
    Args:
        rules: List of retrieved rules
    
    Returns:
        Formatted string for display
    """
    if not rules:
        return "No rules found."
    
    display_parts = []
    
    for idx, result in enumerate(rules, 1):
        rule = result.rule
        display_parts.append(f"**{idx}. {rule.rule_name}** (Relevance: {result.score:.1%})")
        display_parts.append(f"   {rule.rule_text}")
        display_parts.append(f"   Versions: {', '.join(rule.applicable_versions)}")
        
        if rule.response and (rule.response.get('sql') or rule.response.get('SQL')):
            sql_content = rule.response.get('sql') or rule.response.get('SQL')
            display_parts.append(f"   SQL: `{sql_content[:100]}{'...' if len(sql_content) > 100 else ''}`")
        
        display_parts.append("")
    
    return "\n".join(display_parts)

