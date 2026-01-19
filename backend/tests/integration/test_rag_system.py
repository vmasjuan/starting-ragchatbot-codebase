"""Integration tests for RAG System"""

from dataclasses import dataclass
from unittest.mock import MagicMock, Mock, patch

import pytest
from rag_system import RAGSystem


@dataclass
class MockConfig:
    """Mock config for testing"""

    ANTHROPIC_API_KEY: str = "test_key"
    ANTHROPIC_MODEL: str = "claude-sonnet-4-20250514"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    MAX_RESULTS: int = 0  # Default to bug value
    MAX_HISTORY: int = 2
    CHROMA_PATH: str = "./test_db"


def test_rag_query_with_max_results_zero_returns_no_content():
    """CRITICAL: End-to-end test proving MAX_RESULTS=0 causes query failures"""
    # Setup: Mock all external dependencies with MAX_RESULTS=0
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                # Mock ChromaDB to return empty results (simulating n_results=0)
                mock_collection = Mock()
                mock_collection.query.return_value = {
                    "documents": [[]],  # Empty due to n_results=0
                    "metadatas": [[]],
                    "distances": [[]],
                }
                mock_collection.get.return_value = {"ids": ["Test Course"]}

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock Anthropic to use search tool
                mock_tool_response = Mock()
                mock_tool_response.stop_reason = "tool_use"
                mock_tool_block = Mock()
                mock_tool_block.type = "tool_use"
                mock_tool_block.name = "search_course_content"
                mock_tool_block.id = "tool_123"
                mock_tool_block.input = {"query": "prompt caching"}
                mock_tool_response.content = [mock_tool_block]

                mock_final_response = Mock()
                mock_final_response.stop_reason = "end_turn"
                mock_final_text = Mock()
                mock_final_text.text = (
                    "I don't have information about that in the course materials."
                )
                mock_final_response.content = [mock_final_text]

                mock_anthropic.return_value.messages.create.side_effect = [
                    mock_tool_response,
                    mock_final_response,
                ]

                # Create RAG system with MAX_RESULTS=0 (the bug!)
                config = MockConfig(MAX_RESULTS=0)
                rag = RAGSystem(config=config)

                # Execute query
                response, sources = rag.query("What is prompt caching?", session_id="test_session")

                # Verify: Should indicate no content available
                assert "don't have" in response.lower() or "no" in response.lower()
                assert len(sources) == 0

                # Verify: ChromaDB was queried with n_results=0
                # (This is the root cause of the bug)
                query_calls = [
                    call
                    for call in mock_collection.query.call_args_list
                    if call.kwargs.get("n_results") == 0
                ]
                assert len(query_calls) > 0, "ChromaDB should have been called with n_results=0"


def test_rag_query_with_valid_max_results_returns_content():
    """Proves system works correctly with MAX_RESULTS=5"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                # Mock ChromaDB to return 5 documents
                mock_collection = Mock()
                mock_collection.query.return_value = {
                    "documents": [
                        [
                            "Prompt caching allows you to cache parts of your prompt.",
                            "This reduces costs and latency for repeated requests.",
                            "Caching is available in Claude API.",
                            "You can cache up to 32K tokens.",
                            "Cached prompts are billed at lower rates.",
                        ]
                    ],
                    "metadatas": [
                        [
                            {
                                "course_title": "Claude API Course",
                                "lesson_number": 1,
                                "chunk_index": 0,
                            },
                            {
                                "course_title": "Claude API Course",
                                "lesson_number": 1,
                                "chunk_index": 1,
                            },
                            {
                                "course_title": "Claude API Course",
                                "lesson_number": 1,
                                "chunk_index": 2,
                            },
                            {
                                "course_title": "Claude API Course",
                                "lesson_number": 2,
                                "chunk_index": 3,
                            },
                            {
                                "course_title": "Claude API Course",
                                "lesson_number": 2,
                                "chunk_index": 4,
                            },
                        ]
                    ],
                    "distances": [[0.1, 0.15, 0.2, 0.25, 0.3]],
                }
                mock_collection.get.return_value = {
                    "ids": ["Claude API Course"],
                    "metadatas": [
                        {
                            "title": "Claude API Course",
                            "lessons_json": '[{"lesson_number": 1, "lesson_link": "https://example.com/lesson1"}]',
                        }
                    ],
                }

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock Anthropic to use search tool
                mock_tool_response = Mock()
                mock_tool_response.stop_reason = "tool_use"
                mock_tool_block = Mock()
                mock_tool_block.type = "tool_use"
                mock_tool_block.name = "search_course_content"
                mock_tool_block.id = "tool_456"
                mock_tool_block.input = {"query": "prompt caching"}
                mock_tool_response.content = [mock_tool_block]

                mock_final_response = Mock()
                mock_final_response.stop_reason = "end_turn"
                mock_final_text = Mock()
                mock_final_text.text = "Prompt caching allows you to cache parts of your prompt, reducing costs and latency."
                mock_final_response.content = [mock_final_text]

                mock_anthropic.return_value.messages.create.side_effect = [
                    mock_tool_response,
                    mock_final_response,
                ]

                # Create RAG system with MAX_RESULTS=5 (the fix!)
                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute query
                response, sources = rag.query("What is prompt caching?", session_id="test_session")

                # Verify: Should contain actual content
                assert "prompt caching" in response.lower()
                assert len(sources) > 0
                assert sources[0]["text"] == "Claude API Course - Lesson 1"

                # Verify: ChromaDB was queried with n_results=5
                query_calls = [
                    call
                    for call in mock_collection.query.call_args_list
                    if call.kwargs.get("n_results") == 5
                ]
                assert len(query_calls) > 0, "ChromaDB should have been called with n_results=5"


def test_rag_query_general_knowledge_no_tool_use():
    """Test query that doesn't require tool use (general knowledge)"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                mock_collection = Mock()
                mock_collection.get.return_value = {"ids": []}

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock Anthropic to respond directly without tool use
                mock_response = Mock()
                mock_response.stop_reason = "end_turn"
                mock_text_block = Mock()
                mock_text_block.text = (
                    "Python is a high-level programming language known for its simplicity."
                )
                mock_response.content = [mock_text_block]

                mock_anthropic.return_value.messages.create.return_value = mock_response

                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute general knowledge query
                response, sources = rag.query("What is Python?", session_id="test_session")

                # Verify: Direct response without tool use
                assert "python" in response.lower()
                assert len(sources) == 0  # No tool was used, so no sources


def test_rag_query_with_course_filter():
    """Test query with course name filtering"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                # Setup collections
                catalog_collection = Mock()
                catalog_collection.query.return_value = {
                    "documents": [["MCP Guide"]],
                    "metadatas": [[{"title": "MCP Guide"}]],
                    "distances": [[0.1]],
                }

                content_collection = Mock()
                content_collection.query.return_value = {
                    "documents": [["MCP stands for Model Context Protocol."]],
                    "metadatas": [
                        [{"course_title": "MCP Guide", "lesson_number": 1, "chunk_index": 0}]
                    ],
                    "distances": [[0.1]],
                }
                content_collection.get.return_value = {"ids": []}

                mock_client = Mock()

                def get_collection_side_effect(name, embedding_function=None):
                    if name == "course_catalog":
                        return catalog_collection
                    else:
                        return content_collection

                mock_client.get_or_create_collection.side_effect = get_collection_side_effect
                mock_chroma.return_value = mock_client

                # Mock Anthropic
                mock_tool_response = Mock()
                mock_tool_response.stop_reason = "tool_use"
                mock_tool_block = Mock()
                mock_tool_block.type = "tool_use"
                mock_tool_block.name = "search_course_content"
                mock_tool_block.id = "tool_789"
                mock_tool_block.input = {"query": "MCP", "course_name": "MCP"}
                mock_tool_response.content = [mock_tool_block]

                mock_final_response = Mock()
                mock_final_response.stop_reason = "end_turn"
                mock_final_text = Mock()
                mock_final_text.text = "MCP stands for Model Context Protocol."
                mock_final_response.content = [mock_final_text]

                mock_anthropic.return_value.messages.create.side_effect = [
                    mock_tool_response,
                    mock_final_response,
                ]

                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute with course filter (simulated via tool input)
                response, sources = rag.query(
                    "What is MCP in the MCP course?", session_id="test_session"
                )

                # Verify: Response contains MCP information
                assert "mcp" in response.lower()


def test_query_maintains_conversation_history():
    """Test that conversation history is maintained across queries"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                mock_collection = Mock()
                mock_collection.get.return_value = {"ids": []}

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock Anthropic responses
                mock_response1 = Mock()
                mock_response1.stop_reason = "end_turn"
                mock_text1 = Mock()
                mock_text1.text = "First response."
                mock_response1.content = [mock_text1]

                mock_response2 = Mock()
                mock_response2.stop_reason = "end_turn"
                mock_text2 = Mock()
                mock_text2.text = "Second response with context."
                mock_response2.content = [mock_text2]

                mock_anthropic.return_value.messages.create.side_effect = [
                    mock_response1,
                    mock_response2,
                ]

                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute first query
                response1, sources1 = rag.query("First question", session_id="test_session_123")

                # Execute second query with same session
                response2, sources2 = rag.query("Follow-up question", session_id="test_session_123")

                # Verify: Second call includes conversation history
                second_call_kwargs = mock_anthropic.return_value.messages.create.call_args_list[
                    1
                ].kwargs
                assert "Previous conversation" in second_call_kwargs["system"]


def test_query_error_propagation():
    """Test that errors are handled gracefully"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                mock_collection = Mock()
                # Simulate ChromaDB error
                mock_collection.query.side_effect = Exception("Database error")
                mock_collection.get.return_value = {"ids": []}

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock Anthropic to use tool
                mock_tool_response = Mock()
                mock_tool_response.stop_reason = "tool_use"
                mock_tool_block = Mock()
                mock_tool_block.type = "tool_use"
                mock_tool_block.name = "search_course_content"
                mock_tool_block.id = "tool_error"
                mock_tool_block.input = {"query": "test"}
                mock_tool_response.content = [mock_tool_block]

                mock_final_response = Mock()
                mock_final_response.stop_reason = "end_turn"
                mock_final_text = Mock()
                mock_final_text.text = "There was an error searching the database."
                mock_final_response.content = [mock_final_text]

                mock_anthropic.return_value.messages.create.side_effect = [
                    mock_tool_response,
                    mock_final_response,
                ]

                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute query (should not raise exception)
                response, sources = rag.query("test query", session_id="test_session")

                # Verify: Error is handled gracefully
                assert "error" in response.lower()


def test_query_returns_empty_list_when_no_sources():
    """Test that empty sources list is returned when tool isn't used"""
    with patch("anthropic.Anthropic") as mock_anthropic:
        with patch("chromadb.PersistentClient") as mock_chroma:
            with patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"):
                mock_collection = Mock()
                mock_collection.get.return_value = {"ids": []}

                mock_client = Mock()
                mock_client.get_or_create_collection.return_value = mock_collection
                mock_chroma.return_value = mock_client

                # Mock direct response (no tool use)
                mock_response = Mock()
                mock_response.stop_reason = "end_turn"
                mock_text = Mock()
                mock_text.text = "Direct answer."
                mock_response.content = [mock_text]

                mock_anthropic.return_value.messages.create.return_value = mock_response

                config = MockConfig(MAX_RESULTS=5)
                rag = RAGSystem(config=config)

                # Execute query
                response, sources = rag.query("general question", session_id="test_session")

                # Verify: Sources is empty list, not None
                assert sources == []
                assert isinstance(sources, list)
