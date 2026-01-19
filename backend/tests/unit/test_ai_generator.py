"""Unit tests for AI Generator"""
import pytest
from unittest.mock import Mock, patch
from ai_generator import AIGenerator


def test_generate_response_without_tools():
    """Test direct response without tool execution"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock response without tool use
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_text_block = Mock()
        mock_text_block.text = "This is a direct response from Claude."
        mock_response.content = [mock_text_block]

        mock_client.messages.create.return_value = mock_response
        mock_anthropic_class.return_value = mock_client

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute without tools
        result = generator.generate_response(query="What is Python?")

        # Verify: Single API call made, response returned
        assert mock_client.messages.create.call_count == 1
        assert result == "This is a direct response from Claude."


def test_generate_response_with_tool_execution_empty_results(mock_tool_manager):
    """CRITICAL: Proves AI Generator handles empty tool results (bug scenario)"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock first response: Claude wants to use tool
        mock_tool_response = Mock()
        mock_tool_response.stop_reason = "tool_use"
        mock_tool_block = Mock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.name = "search_course_content"
        mock_tool_block.id = "tool_123"
        mock_tool_block.input = {"query": "What is prompt caching?"}
        mock_tool_response.content = [mock_tool_block]

        # Mock second response: Claude synthesizes answer after getting empty results
        mock_final_response = Mock()
        mock_final_response.stop_reason = "end_turn"
        mock_final_text = Mock()
        mock_final_text.text = "I don't have information about that topic in the course materials."
        mock_final_response.content = [mock_final_text]

        mock_client.messages.create.side_effect = [mock_tool_response, mock_final_response]
        mock_anthropic_class.return_value = mock_client

        # Setup tool manager that returns empty results
        mock_tool_manager.execute_tool.return_value = "No relevant content found."

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute with tools
        result = generator.generate_response(
            query="What is prompt caching?",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Two API calls made, tool executed, final response returned
        assert mock_client.messages.create.call_count == 2
        mock_tool_manager.execute_tool.assert_called_once_with("search_course_content", query="What is prompt caching?")
        assert "don't have information" in result.lower()


def test_generate_response_with_tool_execution_valid_results(mock_tool_manager):
    """Test AI Generator with valid tool results"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock first response: Tool use
        mock_tool_response = Mock()
        mock_tool_response.stop_reason = "tool_use"
        mock_tool_block = Mock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.name = "search_course_content"
        mock_tool_block.id = "tool_456"
        mock_tool_block.input = {"query": "prompt caching"}
        mock_tool_response.content = [mock_tool_block]

        # Mock second response: Synthesized answer with content
        mock_final_response = Mock()
        mock_final_response.stop_reason = "end_turn"
        mock_final_text = Mock()
        mock_final_text.text = "Prompt caching allows you to reuse previously cached prompts to reduce costs and latency."
        mock_final_response.content = [mock_final_text]

        mock_client.messages.create.side_effect = [mock_tool_response, mock_final_response]
        mock_anthropic_class.return_value = mock_client

        # Setup tool manager with valid results
        mock_tool_manager.execute_tool.return_value = "[Course Name - Lesson 1]\nPrompt caching is a feature..."

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute
        result = generator.generate_response(
            query="What is prompt caching?",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Two API calls, tool executed with valid results
        assert mock_client.messages.create.call_count == 2
        mock_tool_manager.execute_tool.assert_called_once()
        assert "prompt caching" in result.lower()


def test_handle_tool_execution_with_multiple_tools(mock_tool_manager):
    """Test handling multiple tool calls in single response"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock first response: Multiple tool uses
        mock_tool_response = Mock()
        mock_tool_response.stop_reason = "tool_use"

        mock_tool_block1 = Mock()
        mock_tool_block1.type = "tool_use"
        mock_tool_block1.name = "search_course_content"
        mock_tool_block1.id = "tool_1"
        mock_tool_block1.input = {"query": "topic 1"}

        mock_tool_block2 = Mock()
        mock_tool_block2.type = "tool_use"
        mock_tool_block2.name = "search_course_content"
        mock_tool_block2.id = "tool_2"
        mock_tool_block2.input = {"query": "topic 2"}

        mock_tool_response.content = [mock_tool_block1, mock_tool_block2]

        # Mock second response
        mock_final_response = Mock()
        mock_final_response.stop_reason = "end_turn"
        mock_final_text = Mock()
        mock_final_text.text = "Combined information from both searches."
        mock_final_response.content = [mock_final_text]

        mock_client.messages.create.side_effect = [mock_tool_response, mock_final_response]
        mock_anthropic_class.return_value = mock_client

        # Setup tool manager
        mock_tool_manager.execute_tool.side_effect = ["Result 1", "Result 2"]

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute
        result = generator.generate_response(
            query="complex query",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Both tools were executed
        assert mock_tool_manager.execute_tool.call_count == 2
        assert mock_client.messages.create.call_count == 2


def test_conversation_history_included_in_system_prompt():
    """Test that conversation history is included in system prompt"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_text_block = Mock()
        mock_text_block.text = "Response with context."
        mock_response.content = [mock_text_block]

        mock_client.messages.create.return_value = mock_response
        mock_anthropic_class.return_value = mock_client

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute with conversation history
        conversation_history = "User: Previous question\nAssistant: Previous answer"
        result = generator.generate_response(
            query="Follow-up question",
            conversation_history=conversation_history
        )

        # Verify: System prompt includes history
        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert "Previous conversation" in call_kwargs["system"]
        assert conversation_history in call_kwargs["system"]


def test_generate_response_with_tools_but_no_tool_use():
    """Test when tools are available but Claude doesn't use them"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock response: Direct answer despite tools being available
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_text_block = Mock()
        mock_text_block.text = "I can answer this from my general knowledge."
        mock_response.content = [mock_text_block]

        mock_client.messages.create.return_value = mock_response
        mock_anthropic_class.return_value = mock_client

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute with tools available
        result = generator.generate_response(
            query="What is Python?",
            tools=[{"name": "search_course_content"}],
            tool_manager=Mock()
        )

        # Verify: Only one API call, no tool execution
        assert mock_client.messages.create.call_count == 1
        assert result == "I can answer this from my general knowledge."


def test_system_prompt_is_static():
    """Test that SYSTEM_PROMPT is a class-level constant"""
    # Verify SYSTEM_PROMPT exists as class attribute
    assert hasattr(AIGenerator, 'SYSTEM_PROMPT')
    assert isinstance(AIGenerator.SYSTEM_PROMPT, str)
    assert len(AIGenerator.SYSTEM_PROMPT) > 0


def test_base_params_configured_correctly():
    """Test that base parameters are set correctly"""
    with patch('anthropic.Anthropic'):
        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Verify base params are set
        assert generator.base_params["model"] == "claude-sonnet-4-20250514"
        assert generator.base_params["temperature"] == 0
        assert generator.base_params["max_tokens"] == 800


def test_tool_results_formatted_correctly(mock_tool_manager):
    """Test that tool results are formatted with correct structure for API"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Mock tool use response
        mock_tool_response = Mock()
        mock_tool_response.stop_reason = "tool_use"
        mock_tool_block = Mock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.name = "search_course_content"
        mock_tool_block.id = "tool_789"
        mock_tool_block.input = {"query": "test"}
        mock_tool_response.content = [mock_tool_block]

        # Mock final response
        mock_final_response = Mock()
        mock_final_response.stop_reason = "end_turn"
        mock_final_text = Mock()
        mock_final_text.text = "Final answer."
        mock_final_response.content = [mock_final_text]

        mock_client.messages.create.side_effect = [mock_tool_response, mock_final_response]
        mock_anthropic_class.return_value = mock_client

        mock_tool_manager.execute_tool.return_value = "Tool result content"

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        # Execute
        result = generator.generate_response(
            query="test",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Second API call has tool results in correct format
        second_call_kwargs = mock_client.messages.create.call_args_list[1].kwargs
        messages = second_call_kwargs["messages"]

        # Find the tool result message
        tool_result_message = None
        for msg in messages:
            if msg["role"] == "user" and isinstance(msg["content"], list):
                tool_result_message = msg
                break

        assert tool_result_message is not None
        assert len(tool_result_message["content"]) == 1
        tool_result = tool_result_message["content"][0]
        assert tool_result["type"] == "tool_result"
        assert tool_result["tool_use_id"] == "tool_789"
        assert tool_result["content"] == "Tool result content"


def test_sequential_tool_calling_two_rounds(mock_tool_manager):
    """Test full 2-round sequential tool calling flow"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Round 1: tool_use response
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_tool_block = Mock()
        round1_tool_block.type = "tool_use"
        round1_tool_block.name = "get_course_outline"
        round1_tool_block.id = "tool_round1"
        round1_tool_block.input = {"course_name": "Claude API"}
        round1_response.content = [round1_tool_block]

        # Round 2: tool_use response
        round2_response = Mock()
        round2_response.stop_reason = "tool_use"
        round2_tool_block = Mock()
        round2_tool_block.type = "tool_use"
        round2_tool_block.name = "search_course_content"
        round2_tool_block.id = "tool_round2"
        round2_tool_block.input = {"query": "prompt caching"}
        round2_response.content = [round2_tool_block]

        # Final: end_turn response
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_text = Mock()
        final_text.text = "Based on the course outline and search results, prompt caching is covered in lesson 3."
        final_response.content = [final_text]

        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response,
            final_response
        ]
        mock_anthropic_class.return_value = mock_client

        mock_tool_manager.execute_tool.side_effect = [
            "Course: Claude API\nLesson 3: Prompt Caching",
            "Prompt caching content..."
        ]

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        result = generator.generate_response(
            query="What lesson covers prompt caching in Claude API course?",
            tools=[{"name": "get_course_outline"}, {"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify external behavior
        assert mock_client.messages.create.call_count == 3
        assert mock_tool_manager.execute_tool.call_count == 2
        assert "prompt caching" in result.lower()


def test_sequential_tool_calling_stops_early(mock_tool_manager):
    """Test early termination when Claude doesn't use tools in round 2"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Round 1: tool_use response
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_tool_block = Mock()
        round1_tool_block.type = "tool_use"
        round1_tool_block.name = "search_course_content"
        round1_tool_block.id = "tool_round1"
        round1_tool_block.input = {"query": "test"}
        round1_response.content = [round1_tool_block]

        # Round 2: end_turn (no more tools)
        round2_response = Mock()
        round2_response.stop_reason = "end_turn"
        round2_text = Mock()
        round2_text.text = "Based on the search results, here's the answer."
        round2_response.content = [round2_text]

        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response
        ]
        mock_anthropic_class.return_value = mock_client

        mock_tool_manager.execute_tool.return_value = "Search results..."

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        result = generator.generate_response(
            query="test query",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Only 2 API calls (early termination), 1 tool execution
        assert mock_client.messages.create.call_count == 2
        assert mock_tool_manager.execute_tool.call_count == 1
        assert "answer" in result.lower()


def test_sequential_tool_calling_max_rounds_exceeded(mock_tool_manager):
    """Test max rounds enforcement - forces final response after 2 rounds"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Round 1: tool_use response
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_tool_block = Mock()
        round1_tool_block.type = "tool_use"
        round1_tool_block.name = "search_course_content"
        round1_tool_block.id = "tool_round1"
        round1_tool_block.input = {"query": "query1"}
        round1_response.content = [round1_tool_block]

        # Round 2: tool_use response (still wants to use tools)
        round2_response = Mock()
        round2_response.stop_reason = "tool_use"
        round2_tool_block = Mock()
        round2_tool_block.type = "tool_use"
        round2_tool_block.name = "search_course_content"
        round2_tool_block.id = "tool_round2"
        round2_tool_block.input = {"query": "query2"}
        round2_response.content = [round2_tool_block]

        # Final forced response (without tools)
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_text = Mock()
        final_text.text = "Final synthesized answer based on all results."
        final_response.content = [final_text]

        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response,
            final_response
        ]
        mock_anthropic_class.return_value = mock_client

        mock_tool_manager.execute_tool.side_effect = ["Result 1", "Result 2"]

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        result = generator.generate_response(
            query="complex query",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: 3 API calls (2 with tools, 1 forced without), 2 tool executions
        assert mock_client.messages.create.call_count == 3
        assert mock_tool_manager.execute_tool.call_count == 2
        assert "final" in result.lower()


def test_sequential_tool_execution_with_error_in_round_1(mock_tool_manager):
    """Test graceful error handling when tool fails in first round"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Round 1: tool_use response
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_tool_block = Mock()
        round1_tool_block.type = "tool_use"
        round1_tool_block.name = "search_course_content"
        round1_tool_block.id = "tool_round1"
        round1_tool_block.input = {"query": "test"}
        round1_response.content = [round1_tool_block]

        # Round 2: Claude receives error and responds
        round2_response = Mock()
        round2_response.stop_reason = "end_turn"
        round2_text = Mock()
        round2_text.text = "I encountered an error searching. Please try again."
        round2_response.content = [round2_text]

        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response
        ]
        mock_anthropic_class.return_value = mock_client

        # Tool execution raises exception
        mock_tool_manager.execute_tool.side_effect = Exception("Database connection failed")

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        result = generator.generate_response(
            query="test query",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Tool was called, error was handled, Claude received error message
        assert mock_client.messages.create.call_count == 2
        assert mock_tool_manager.execute_tool.call_count == 1
        assert "error" in result.lower()


def test_sequential_different_tools_per_round(mock_tool_manager):
    """Test real-world scenario: get_course_outline → search_course_content"""
    with patch('anthropic.Anthropic') as mock_anthropic_class:
        mock_client = Mock()

        # Round 1: get_course_outline
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_tool_block = Mock()
        round1_tool_block.type = "tool_use"
        round1_tool_block.name = "get_course_outline"
        round1_tool_block.id = "tool_round1"
        round1_tool_block.input = {"course_name": "Anthropic API"}
        round1_response.content = [round1_tool_block]

        # Round 2: search_course_content
        round2_response = Mock()
        round2_response.stop_reason = "tool_use"
        round2_tool_block = Mock()
        round2_tool_block.type = "tool_use"
        round2_tool_block.name = "search_course_content"
        round2_tool_block.id = "tool_round2"
        round2_tool_block.input = {"query": "vision capabilities"}
        round2_response.content = [round2_tool_block]

        # Final response
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_text = Mock()
        final_text.text = "Based on the outline, lesson 5 covers vision. The search reveals detailed vision API usage."
        final_response.content = [final_text]

        mock_client.messages.create.side_effect = [
            round1_response,
            round2_response,
            final_response
        ]
        mock_anthropic_class.return_value = mock_client

        mock_tool_manager.execute_tool.side_effect = [
            "Course: Anthropic API\nLesson 5: Vision Capabilities",
            "Vision API allows image analysis..."
        ]

        generator = AIGenerator(api_key="test_key", model="claude-sonnet-4-20250514")

        result = generator.generate_response(
            query="What lesson in Anthropic API course covers vision and what does it teach?",
            tools=[{"name": "get_course_outline"}, {"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )

        # Verify: Both tools executed in sequence, different tool names
        assert mock_client.messages.create.call_count == 3
        assert mock_tool_manager.execute_tool.call_count == 2

        # Verify correct tools were called
        call_args_list = mock_tool_manager.execute_tool.call_args_list
        assert call_args_list[0][0][0] == "get_course_outline"
        assert call_args_list[1][0][0] == "search_course_content"

        assert "vision" in result.lower()
