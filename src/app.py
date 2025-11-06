"""Gradio UI application for the rules chatbot system."""

import logging
import gradio as gr
from typing import List, Tuple, Optional, Dict, Any
import json

from src.config import settings
from src.retrieval import search_rules, hybrid_search
from src.prompt_builder import build_prompt, format_rules_for_display
from src.chat_manager import chat_manager
from src.data_models import RetrievalResult

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RulesChatbotApp:
    """Main Gradio application for the rules chatbot."""
    
    def __init__(self):
        """Initialize the application."""
        self.current_session_id: Optional[str] = None
        self.llm_provider = None
        self._initialize_llm()
    
    def _initialize_llm(self) -> None:
        """Initialize LLM provider based on configuration."""
        try:
            provider = settings.LLM_PROVIDER.lower() if settings.LLM_PROVIDER else "mock"
            if provider == "openai":
                try:
                    import openai
                    self.llm_provider = "openai"
                    logger.info("Using OpenAI as LLM provider")
                except ImportError:
                    logger.warning("OpenAI package not installed, falling back to mock")
                    self.llm_provider = "mock"
            elif provider == "anthropic":
                try:
                    import anthropic
                    self.llm_provider = "anthropic"
                    logger.info("Using Anthropic as LLM provider")
                except ImportError:
                    logger.warning("Anthropic package not installed, falling back to mock")
                    self.llm_provider = "mock"
            else:
                self.llm_provider = "mock"
                logger.info("Using mock LLM provider (no API calls)")
        except Exception as e:
            logger.warning(f"Could not initialize LLM provider: {e}. Using mock.")
            self.llm_provider = "mock"
    
    def _call_llm(self, prompt: str) -> str:
        """
        Call the LLM with the given prompt.
        
        Args:
            prompt: The prompt to send to the LLM
        
        Returns:
            LLM response text
        """
        if self.llm_provider == "mock":
            # Mock response for testing without API
            return self._generate_mock_response(prompt)
        
        try:
            if self.llm_provider == "openai":
                import openai
                client = openai.OpenAI(
                    api_key=settings.LLM_API_KEY,
                    base_url=settings.LLM_API_BASE_URL
                )
                response = client.chat.completions.create(
                    model=settings.LLM_MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS
                )
                return response.choices[0].message.content
            
            elif self.llm_provider == "anthropic":
                import anthropic
                client = anthropic.Anthropic(api_key=settings.LLM_API_KEY)
                response = client.messages.create(
                    model=settings.LLM_MODEL_NAME,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    temperature=settings.LLM_TEMPERATURE,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text
        
        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            return f"I apologize, but I encountered an error: {str(e)}. Please check your API configuration."
    
    def _generate_mock_response(self, prompt: str) -> str:
        """Generate a mock response for testing."""
        # Simple mock that acknowledges the query
        if "SQL" in prompt or "sql" in prompt:
            return "Based on the business rules provided, here are the relevant SQL queries and their explanations. The rules contain validation logic that should be applied to ensure data integrity."
        else:
            return "I found relevant business rules for your query. Please review the rules shown below for more details. If you need specific SQL queries or validation logic, please ask."
    
    def chat_response(
        self,
        message: str,
        history: List[Tuple[str, str]],
        session_id: Optional[str]
    ) -> Tuple[str, List[Tuple[str, str]], Optional[str]]:
        """
        Process a chat message and generate response.
        
        Args:
            message: User message
            history: Chat history
            session_id: Current session ID
        
        Returns:
            Tuple of (empty string, updated history, session_id)
        """
        if not message or not message.strip():
            return "", history, session_id
        
        # Ensure we have a session
        if not session_id:
            session_id = chat_manager.create_chat_session()
        
        try:
            # Add user message to history
            chat_manager.add_message(session_id, "user", message)
            history.append((message, ""))
            
            # Search for relevant rules
            retrieved_rules = hybrid_search(message, top_k=settings.RETRIEVAL_TOP_K)
            
            # Get chat history for context
            chat_history = chat_manager.get_chat_history(session_id)
            chat_history_formatted = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in chat_history[:-1]  # Exclude current message
            ]
            
            # Build prompt
            prompt = build_prompt(message, retrieved_rules, chat_history_formatted)
            
            # Get LLM response
            response = self._call_llm(prompt)
            
            # Add assistant response to history
            chat_manager.add_message(
                session_id,
                "assistant",
                response,
                metadata={
                    "retrieved_rules_count": len(retrieved_rules),
                    "retrieved_rules": [r.rule.rule_name for r in retrieved_rules]
                }
            )
            
            # Update history
            history[-1] = (message, response)
            
            return "", history, session_id
        
        except Exception as e:
            logger.error(f"Error processing chat message: {e}")
            error_msg = f"I encountered an error: {str(e)}"
            history.append((message, error_msg))
            return "", history, session_id
    
    def create_new_chat(self) -> Tuple[str, List[Tuple[str, str]], str]:
        """Create a new chat session."""
        session_id = chat_manager.create_chat_session()
        logger.info(f"Created new chat session: {session_id}")
        return "", [], session_id
    
    def load_chat(self, session_id: str) -> Tuple[List[Tuple[str, str]], str]:
        """
        Load an existing chat session.
        
        Args:
            session_id: Session ID to load
        
        Returns:
            Tuple of (history, session_id)
        """
        if not session_id:
            return [], ""
        
        try:
            messages = chat_manager.get_chat_history(session_id)
            history = []
            
            for msg in messages:
                if msg["role"] == "user":
                    history.append((msg["content"], ""))
                elif msg["role"] == "assistant" and history:
                    history[-1] = (history[-1][0], msg["content"])
            
            return history, session_id
        
        except Exception as e:
            logger.error(f"Error loading chat: {e}")
            return [], ""
    
    def delete_chat(self, session_id: str) -> Tuple[str, List[List[str]]]:
        """
        Delete a chat session.
        
        Args:
            session_id: Session ID to delete
        
        Returns:
            Tuple of (status message, updated chat list)
        """
        if not session_id:
            return "No session selected", self._get_chat_list()
        
        success = chat_manager.delete_chat(session_id)
        if success:
            return f"Deleted chat session: {session_id}", self._get_chat_list()
        else:
            return "Session not found", self._get_chat_list()
    
    def _get_chat_list(self) -> List[List[str]]:
        """Get list of chats formatted for Gradio dataframe."""
        chats = chat_manager.list_all_chats()
        return [
            [
                chat['title'] or "Untitled",
                str(chat['message_count']),
                chat['updated_at'][:19] if chat.get('updated_at') else ""
            ]
            for chat in chats
        ]
    
    def build_ui(self) -> gr.Blocks:
        """Build and return the Gradio UI."""
        with gr.Blocks(title="Rules Chatbot", theme=gr.themes.Soft()) as app:
            gr.Markdown("# Business Rules Chatbot")
            gr.Markdown("Ask questions about business rules and get answers with relevant SQL queries.")
            
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Chat",
                        height=500,
                        show_copy_button=True
                    )
                    
                    with gr.Row():
                        msg = gr.Textbox(
                            label="Your Message",
                            placeholder="Ask about business rules...",
                            scale=4,
                            show_label=False
                        )
                        submit_btn = gr.Button("Send", variant="primary", scale=1)
                    
                    with gr.Row():
                        new_chat_btn = gr.Button("New Chat", variant="secondary")
                        clear_btn = gr.Button("Clear", variant="secondary")
                    
                    # Hidden state for session ID
                    session_state = gr.State(value=None)
                
                with gr.Column(scale=1):
                    gr.Markdown("### Chat Sessions")
                    
                    chat_list = gr.Dataframe(
                        headers=["Chat", "Messages", "Last Updated"],
                        label="Your Chats",
                        interactive=False,
                        height=300,
                        value=[]
                    )
                    
                    refresh_chats_btn = gr.Button("Refresh", variant="secondary", size="sm")
                    
                    gr.Markdown("### Options")
                    gr.Markdown(f"**Model:** {settings.EMBEDDING_MODEL_NAME}")
                    gr.Markdown(f"**Top-K:** {settings.RETRIEVAL_TOP_K}")
                    
                    # Rules display
                    rules_display = gr.Markdown(
                        "### Retrieved Rules\n*Rules will appear here after your first query.*",
                        visible=False
                    )
            
            # Event handlers
            def submit_message(message, history, session_id):
                return self.chat_response(message, history, session_id)
            
            def refresh_chats():
                chats = chat_manager.list_all_chats()
                if chats:
                    return [
                        [
                            chat['title'] or "Untitled",
                            str(chat['message_count']),
                            chat['updated_at'][:19] if chat.get('updated_at') else ""
                        ]
                        for chat in chats
                    ]
                return []
            
            def update_on_new_chat():
                session_id = chat_manager.create_chat_session()
                return [], session_id, refresh_chats()
            
            def update_on_clear():
                return [], None, refresh_chats()
            
            # Wire up events
            submit_btn.click(
                submit_message,
                inputs=[msg, chatbot, session_state],
                outputs=[msg, chatbot, session_state]
            )
            
            msg.submit(
                submit_message,
                inputs=[msg, chatbot, session_state],
                outputs=[msg, chatbot, session_state]
            )
            
            new_chat_btn.click(
                update_on_new_chat,
                outputs=[chatbot, session_state, chat_list]
            )
            
            clear_btn.click(
                update_on_clear,
                outputs=[chatbot, session_state, chat_list]
            )
            
            refresh_chats_btn.click(
                refresh_chats,
                outputs=[chat_list]
            )
            
            # Initialize chat list
            app.load(
                refresh_chats,
                outputs=[chat_list]
            )
        
        return app


def main():
    """Main entry point for the application."""
    app_instance = RulesChatbotApp()
    app = app_instance.build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()

