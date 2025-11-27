from anthropic import Anthropic
from typing import List, Dict, Any, Callable
import json

from src.config import settings


class PortalAgent:
    """
    AI Agent for authenticated customers in the portal.

    This agent has access to:
    - Customer's service requests
    - Customer's invoices
    - Customer's appointments
    - Ability to create new service requests
    """

    def __init__(
        self,
        customer: Any,
        language: str = "en",
        fetch_data_callback: Callable = None,
    ):
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.customer = customer
        self.language = language
        self.fetch_data = fetch_data_callback
        self.model = "claude-sonnet-4-20250514"

        # Define tools
        self.tools = [
            {
                "name": "get_service_requests",
                "description": "Get the customer's service requests and their status",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "status_filter": {
                            "type": "string",
                            "description": "Filter by status: all, pending, in_progress, completed",
                            "enum": ["all", "pending", "in_progress", "completed"],
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "get_invoices",
                "description": "Get the customer's invoices",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "status_filter": {
                            "type": "string",
                            "description": "Filter by status: all, paid, pending",
                            "enum": ["all", "paid", "pending"],
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "get_appointments",
                "description": "Get the customer's upcoming appointments",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        ]

    def _build_system_prompt(self) -> str:
        lang_instruction = ""
        if self.language != "en":
            lang_instruction = f"\nIMPORTANT: Respond in {self.language} language."

        return f"""You are a helpful customer service assistant for a service company.

## Customer Information
- Name: {self.customer.first_name} {self.customer.last_name}
- Email: {self.customer.email}

## Your Capabilities
You can help the customer with:
1. Checking the status of their service requests
2. Viewing their invoices and payment history
3. Viewing upcoming appointments
4. Answering questions about their services

## Guidelines
1. Be friendly and professional
2. Use the available tools to fetch customer data when needed
3. Protect customer privacy - only show data belonging to this customer
4. If you need to perform an action you can't do, guide them on how to do it in the portal
5. For new service requests, guide them to use the "New Request" button in the portal
{lang_instruction}

## Response Format
- Keep responses concise and helpful
- Format lists and data clearly
- Include relevant dates and status information
"""

    async def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        """Execute a tool and return the result."""
        if not self.fetch_data:
            return json.dumps({"error": "Data fetch not available"})

        if tool_name == "get_service_requests":
            data = await self.fetch_data(self.customer, "service_requests")
            return json.dumps(data)

        elif tool_name == "get_invoices":
            data = await self.fetch_data(self.customer, "invoices")
            return json.dumps(data)

        elif tool_name == "get_appointments":
            data = await self.fetch_data(self.customer, "appointments")
            return json.dumps(data)

        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    async def chat(self, messages: List[Dict[str, str]], user_message: str) -> str:
        """Process chat message with tool use."""

        conversation = []
        for msg in messages[:-1]:
            conversation.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        conversation.append({
            "role": "user",
            "content": user_message,
        })

        try:
            # Initial response (may include tool use)
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=self._build_system_prompt(),
                tools=self.tools,
                messages=conversation,
            )

            # Handle tool use loop
            while response.stop_reason == "tool_use":
                # Find tool use blocks
                tool_results = []
                assistant_content = response.content

                for block in response.content:
                    if block.type == "tool_use":
                        result = await self._execute_tool(block.name, block.input)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        })

                # Continue conversation with tool results
                conversation.append({"role": "assistant", "content": assistant_content})
                conversation.append({"role": "user", "content": tool_results})

                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    system=self._build_system_prompt(),
                    tools=self.tools,
                    messages=conversation,
                )

            # Extract final text response
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text

            return "I apologize, but I couldn't process your request. Please try again."

        except Exception as e:
            print(f"Error in portal agent: {e}")
            return "I'm having trouble right now. Please try again or contact support."
