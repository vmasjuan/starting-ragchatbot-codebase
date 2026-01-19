import anthropic
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to tools for searching course information and retrieving course outlines.

Tool Usage Guidelines:
- **search_course_content**: Use for questions about specific course content or detailed educational materials
- **get_course_outline**: Use for questions about course structure, lessons, or when asked for an outline or overview
- **Sequential tool calling allowed**: You may make up to 2 rounds of tool calls to gather information
- **Use sequential calls wisely**: Only make additional tool calls if the first results indicate you need more information
- **Examples of when to use sequential calls**:
  - First get_course_outline to identify a lesson, then search_course_content for that lesson's topic
  - First search for one concept, then search for related concepts if needed for comparison
- Synthesize tool results into accurate, fact-based responses
- If tool yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using tools
- **Course structure/outline questions**: Use get_course_outline tool to retrieve course title, link, and complete lesson list
- **Course-specific content questions**: Use search_course_content tool to find relevant materials
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, tool explanations, or question-type analysis
 - Do not mention "based on the tool results" or similar phrases

When returning course outlines:
- Always include the course title
- Always include the course link
- List all lessons with their numbers and titles in order

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            
        Returns:
            Generated response as string
        """
        
        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Prepare API call parameters efficiently
        api_params = {
            **self.base_params,
            "messages": [{"role": "user", "content": query}],
            "system": system_content
        }
        
        # Add tools if available
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}
        
        # Get response from Claude
        response = self.client.messages.create(**api_params)
        
        # Handle tool execution if needed
        if response.stop_reason == "tool_use" and tool_manager:
            return self._handle_tool_execution(response, api_params, tool_manager)
        
        # Return direct response
        return response.content[0].text
    
    def _handle_tool_execution(self, initial_response, base_params: Dict[str, Any], tool_manager, max_rounds: int = 2):
        """
        Handle sequential tool execution rounds.

        Args:
            initial_response: The response containing initial tool use requests
            base_params: Base API parameters
            tool_manager: Manager to execute tools
            max_rounds: Maximum number of tool call rounds (default: 2)

        Returns:
            Final response text after all tool executions

        Flow:
            - Loop up to max_rounds
            - Each round: execute tools → make API call with tools → check stop_reason
            - Terminate when: (a) max rounds reached, (b) no tool_use in response, (c) error
        """
        # Start with existing messages
        messages = base_params["messages"].copy()

        # Track current response (starts with initial_response)
        current_response = initial_response

        # Track rounds executed
        rounds_executed = 0

        # Iterative loop for sequential tool calling
        while rounds_executed < max_rounds:
            # Termination condition: No tool use in response
            if current_response.stop_reason != "tool_use":
                return current_response.content[0].text

            # Execute all tool calls from current response
            messages.append({"role": "assistant", "content": current_response.content})

            tool_results = []
            for content_block in current_response.content:
                if content_block.type == "tool_use":
                    try:
                        tool_result = tool_manager.execute_tool(
                            content_block.name,
                            **content_block.input
                        )

                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": content_block.id,
                            "content": tool_result
                        })
                    except Exception as e:
                        # Pass error to Claude as tool result
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": content_block.id,
                            "content": f"Error executing tool: {str(e)}",
                            "is_error": True
                        })

            # Add tool results as single message
            if tool_results:
                messages.append({"role": "user", "content": tool_results})

            # Increment round counter
            rounds_executed += 1

            # Make API call - KEEP tools available for next round
            api_params = {
                **self.base_params,
                "messages": messages,
                "system": base_params["system"],
                "tools": base_params["tools"],
                "tool_choice": {"type": "auto"}
            }

            try:
                current_response = self.client.messages.create(**api_params)
            except Exception as e:
                return f"Error during tool processing: {str(e)}"

            # Check if Claude finished reasoning (no more tool use)
            if current_response.stop_reason != "tool_use":
                return current_response.content[0].text

        # Max rounds reached - force final response WITHOUT tools
        messages.append({"role": "assistant", "content": current_response.content})

        final_params = {
            **self.base_params,
            "messages": messages,
            "system": base_params["system"]
            # NO tools parameter - forces text response
        }

        try:
            final_response = self.client.messages.create(**final_params)
            return final_response.content[0].text
        except Exception as e:
            return f"Error generating final response: {str(e)}"