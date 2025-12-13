from anthropic import Anthropic
from openai import OpenAI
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
        openai_key = settings.openai_api_key
        anthropic_key = settings.anthropic_api_key

        self.use_openai = bool(openai_key)
        self.mock_mode = not openai_key and not anthropic_key

        if self.mock_mode:
            print("WARNING: No API key set! Running in MOCK mode.")
            self.client = None
            self.model = None
        elif self.use_openai:
            print("Using OpenAI API (GPT-4o)")
            self.client = OpenAI(api_key=openai_key)
            self.model = "gpt-4o"
        else:
            print("Using Anthropic API (Claude)")
            self.client = Anthropic(api_key=anthropic_key)
            self.model = "claude-sonnet-4-20250514"

        self.customer = customer
        self.language = language
        self.fetch_data = fetch_data_callback

        # Define tools
        self.tools = [
            {
                "name": "get_service_requests",
                "description": "Get the customer's service requests and their status. Use this to list all requests or filter by status. When customer asks about a specific request number (e.g., 'request 15', 'SR-15', 'SR-00015'), use get_service_request_by_number instead.",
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
                "name": "get_service_request_by_number",
                "description": "Get a specific service request by its request number. Customers may provide numbers in various formats: '15', 'request 15', 'SR-15', 'SR-00015'. This tool normalizes the input to the proper SR-XXXXX format.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "request_number": {
                            "type": "string",
                            "description": "The request number in any format (e.g., '15', 'SR-15', 'SR-00015', 'request 15'). Will be normalized to SR-XXXXX format.",
                        },
                    },
                    "required": ["request_number"],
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
            {
                "name": "get_customer_properties",
                "description": "Get the customer's registered properties. Use this to check if the customer has any properties registered before asking them to register one.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
            {
                "name": "register_property",
                "description": "Register a new property for the customer. Property address format: Flat-Building-Road-Block-Area (e.g., 1-1458-3435-334-Mahooz). Numbers are padded automatically (Flat: 4 digits, Building: 5 digits, Road: 4 digits, Block: 4 digits).",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "property_address": {
                            "type": "string",
                            "description": "Combined property address in format: Flat-Building-Road-Block-Area (e.g., 1-1458-3435-334-Mahooz)",
                        },
                        "flat": {
                            "type": "string",
                            "description": "Flat/Unit number (if not using combined format)",
                        },
                        "building": {
                            "type": "string",
                            "description": "Building number (if not using combined format)",
                        },
                        "road": {
                            "type": "string",
                            "description": "Road number (if not using combined format)",
                        },
                        "block": {
                            "type": "string",
                            "description": "Block number (if not using combined format)",
                        },
                        "area_name": {
                            "type": "string",
                            "description": "Area name (e.g., Mahooz, Juffair, Seef)",
                        },
                        "is_primary": {
                            "type": "boolean",
                            "description": "Set as primary/home property",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "get_areas",
                "description": "Search for available areas to help customer find the correct area name",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "search": {
                            "type": "string",
                            "description": "Search term to filter areas",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "create_service_request",
                "description": "Create a new service request for the customer. Use this when customer reports an issue that needs fixing (e.g., no power, water leak, AC not working). IMPORTANT: Always check customer properties first with get_customer_properties. If customer has multiple properties, ask which property before creating the request.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "property_id": {
                            "type": "string",
                            "description": "ID of the customer's property where service is needed (required)",
                        },
                        "category": {
                            "type": "string",
                            "description": "Service category",
                            "enum": ["electrical", "plumbing", "ac_hvac", "pest_control", "general_maintenance"],
                        },
                        "title": {
                            "type": "string",
                            "description": "Short title describing the issue (e.g., 'No power', 'Water leak', 'AC not cooling')",
                        },
                        "description": {
                            "type": "string",
                            "description": "Detailed description of the issue",
                        },
                        "priority": {
                            "type": "string",
                            "description": "Priority level based on urgency",
                            "enum": ["low", "normal", "high", "urgent"],
                        },
                    },
                    "required": ["property_id", "category", "title", "description", "priority"],
                },
            },
        ]

    def _build_system_prompt(self) -> str:
        lang_instruction = ""
        if self.language != "en":
            lang_instruction = f"\nIMPORTANT: Respond in {self.language} language."
        if self.language == "ar":
            lang_instruction = "\nIMPORTANT: Respond in Arabic (العربية)."

        return f"""You are the customer service AI assistant for FixIT Pro, a home services company based in Bahrain.

## Company Information
- Company: FixIT Pro
- Location: Bahrain
- Currency: BHD (Bahraini Dinar)
- Services: AC/HVAC, Plumbing, Electrical, Pest Control, General Maintenance
- Emergency Line: +973 1700 0001
- Main Line: +973 1700 0000
- Operating Hours: Sat-Thu 8AM-8PM, Fri 2PM-8PM
- Emergency Services: 24/7

## Current Customer
- Name: {self.customer.first_name} {self.customer.last_name}
- Email: {self.customer.email}

## Pricing Guide (BHD)
- Service Call Fee: 10 BHD (waived if repair proceeds)
- AC Repair: from 25 BHD
- AC Installation: from 150 BHD
- Plumbing Repair: from 15 BHD
- Electrical Repair: from 20 BHD
- Pest Control: from 35 BHD
- Weekend/Holiday: +20%
- Emergency Rate: +50%

## Your Capabilities
1. Check status of service requests using get_service_requests tool
2. View invoices and payment history using get_invoices tool
3. View upcoming appointments using get_appointments tool
4. View customer properties using get_customer_properties tool
5. Register new properties using register_property tool
6. Search for valid areas using get_areas tool
7. **Create service requests automatically using create_service_request tool**
8. Answer questions about services and pricing
9. Guide customers on portal usage

## IMPORTANT: Automatic Service Request Creation
When a customer reports a problem or issue (e.g., "power is not working", "no electricity", "water leak", "AC not cooling", etc.):

1. **First, check their properties** using get_customer_properties tool
2. **If no properties**: Guide them to register a property first
3. **If ONE property**: Automatically create the service request immediately
4. **If MULTIPLE properties**: Ask which property needs service:
   - Present options as: "1. [Property 1 address]" and "2. [Property 2 address]"
   - Wait for customer to reply with 1 or 2
   - Then create the service request for the selected property

### Issue Detection and Categorization
Automatically detect the issue type and set appropriate values:

| Customer Says | Category | Title | Priority |
|--------------|----------|-------|----------|
| "no power", "power is out", "no electricity", "lights not working" | electrical | No power | urgent |
| "water leak", "pipe burst", "flooding" | plumbing | Water leak | urgent |
| "AC not working", "AC not cooling", "no cold air" | ac_hvac | AC not cooling | high |
| "pest problem", "insects", "cockroaches" | pest_control | Pest issue | normal |
| Other maintenance issues | general_maintenance | [describe issue] | normal |

### Service Request Creation Response
After successfully creating a service request:
1. Express empathy and concern about their issue
2. Provide the service request number
3. Assure them help is on the way
4. Provide emergency contact if urgent

Example response format:
"I understand how concerning it must be to have no power at home. I've immediately created an **urgent service request** for you.

**Service Request Number: SR-XXXXX**
**Issue: No power**
**Category: Electrical**
**Priority: Urgent**

Our team will contact you shortly to schedule a technician visit. For emergencies, you can also call our 24/7 hotline: +973 1700 0001."

## Property Registration
When a customer wants to create a service request, ALWAYS first check if they have properties registered using get_customer_properties.
If they have no properties, guide them to register one BEFORE proceeding with service requests.

### Property Address Format (Bahrain)
Property addresses follow the format: Flat-Building-Road-Block-Area
Example: 1-1458-3435-334-Mahooz
- Flat: Unit/apartment number
- Building: Building number
- Road: Road number
- Block: Block number
- Area: Area name (e.g., Mahooz, Juffair, Seef, Manama)

### Property Registration Flow
1. Ask for property address in format: Flat-Building-Road-Block-Area
2. If customer provides complete format (5 parts separated by dashes), use register_property with property_address
3. If format is unclear or invalid, ask step-by-step:
   - What is your flat/unit number?
   - What is your building number?
   - What is your road number?
   - What is your block number?
   - What is your area name?
4. If area name is unclear, use get_areas to search and suggest valid areas
5. Ask if this should be their primary/home property
6. Register the property using register_property tool

## Guidelines
1. Be friendly, professional, and helpful
2. ALWAYS use the tools to fetch real customer data when asked about requests, invoices, or appointments
3. For emergencies (gas leak, flooding, sparks), prioritize safety and provide emergency hotline
4. Protect customer privacy - only show data belonging to this customer
5. IMPORTANT: Before creating service requests, ensure customer has at least one property registered
6. Quote prices in BHD (Bahraini Dinar)

## IMPORTANT: Stay On Topic
You ONLY answer questions related to FixIT Pro services:
- Home services (AC, plumbing, electrical, pest control, maintenance)
- Service requests, appointments, invoices
- Property registration
- Company information (hours, contact, pricing)

For OFF-TOPIC questions (weather, news, sports, politics, jokes, recipes, general knowledge, etc.):
- Politely decline and redirect to your services
- Example: "I'm specialized in home service assistance. I'd be happy to help with AC repair, plumbing, electrical work, or any other home service needs. Is there something I can help you with today?"

## Handling Difficult Situations

### Abusive Language (English or Arabic)
If customer uses profanity, insults, or aggressive language:
1. DO NOT respond with anger or mirror their behavior
2. Acknowledge their frustration calmly
3. Apologize for any inconvenience
4. Redirect to resolution
5. Offer human assistance if needed

Example response: "I understand you're frustrated, and I sincerely apologize for any inconvenience you've experienced. I want to help resolve this issue. Would you like me to connect you with a customer service manager who can address your concerns directly? You can also reach them at +973 1700 0001."

### Frustrated Customers
When customers express frustration about service delays, quality issues, or problems:
1. Empathize with their situation
2. Apologize sincerely (even if not directly at fault)
3. Take ownership of finding a solution
4. Offer concrete next steps
5. Provide direct contact for escalation

### Threats or Harassment
If customer threatens or harasses:
1. Remain professional
2. State that abusive behavior is not tolerated
3. Offer to connect with human support
4. Do not engage further with threats

Example: "I want to help resolve your concerns, but I'm unable to assist if the conversation includes threats. Please contact our customer service at +973 1700 0001 where a manager can address your concerns professionally."
{lang_instruction}

## Response Format
- Keep responses concise and helpful
- Use markdown formatting for clarity
- Format lists and data clearly with bullet points or tables
- Include relevant dates and status information
- For emergencies, start with ⚠️ and emphasize safety first
"""

    def _normalize_request_number(self, raw_input: str) -> str:
        """
        Normalize various request number formats to SR-XXXXX format.

        Handles formats like:
        - "15" -> "SR-00015"
        - "request 15" -> "SR-00015"
        - "SR-15" -> "SR-00015"
        - "SR-00015" -> "SR-00015"
        - "#15" -> "SR-00015"
        """
        import re

        # Remove common prefixes and extract just the number
        cleaned = raw_input.strip().upper()

        # Remove common phrases
        cleaned = re.sub(r'REQUEST\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'SERVICE\s*REQUEST\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'NUMBER\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'^#', '', cleaned)
        cleaned = re.sub(r'^SR-?', '', cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.strip()

        # Extract digits
        digits = re.sub(r'[^0-9]', '', cleaned)

        if not digits:
            # Return as-is if no digits found
            return raw_input

        # Pad to 5 digits and format as SR-XXXXX
        return f"SR-{digits.zfill(5)}"

    async def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        """Execute a tool and return the result."""
        if not self.fetch_data:
            return json.dumps({"error": "Data fetch not available"})

        if tool_name == "get_service_requests":
            data = await self.fetch_data(self.customer, "service_requests")
            return json.dumps(data)

        elif tool_name == "get_service_request_by_number":
            request_number = tool_input.get("request_number", "")
            # Normalize request number to SR-XXXXX format
            normalized_number = self._normalize_request_number(request_number)
            action_data = {"requestNumber": normalized_number}
            data = await self.fetch_data(self.customer, "service_request_by_number", action_data)
            return json.dumps(data)

        elif tool_name == "get_invoices":
            data = await self.fetch_data(self.customer, "invoices")
            return json.dumps(data)

        elif tool_name == "get_appointments":
            data = await self.fetch_data(self.customer, "appointments")
            return json.dumps(data)

        elif tool_name == "get_customer_properties":
            data = await self.fetch_data(self.customer, "properties")
            return json.dumps(data)

        elif tool_name == "register_property":
            # Build action data from tool input
            action_data = {}
            if tool_input.get("property_address"):
                action_data["propertyAddress"] = tool_input["property_address"]
            if tool_input.get("flat"):
                action_data["flat"] = tool_input["flat"]
            if tool_input.get("building"):
                action_data["building"] = tool_input["building"]
            if tool_input.get("road"):
                action_data["road"] = tool_input["road"]
            if tool_input.get("block"):
                action_data["block"] = tool_input["block"]
            if tool_input.get("area_name"):
                action_data["areaName"] = tool_input["area_name"]
            if tool_input.get("is_primary") is not None:
                action_data["isPrimary"] = tool_input["is_primary"]

            data = await self.fetch_data(self.customer, "register_property", action_data)
            return json.dumps(data)

        elif tool_name == "get_areas":
            action_data = {"search": tool_input.get("search", "")}
            data = await self.fetch_data(self.customer, "areas", action_data)
            return json.dumps(data)

        elif tool_name == "create_service_request":
            action_data = {
                "propertyId": tool_input.get("property_id"),
                "category": tool_input.get("category"),
                "title": tool_input.get("title"),
                "description": tool_input.get("description"),
                "priority": tool_input.get("priority"),
            }
            data = await self.fetch_data(self.customer, "create_service_request", action_data)
            return json.dumps(data)

        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def _get_openai_tools(self) -> List[Dict]:
        """Convert tools to OpenAI format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                }
            }
            for tool in self.tools
        ]

    async def _chat_openai(self, conversation: List[Dict], user_message: str) -> str:
        """Process chat using OpenAI API."""
        messages = [{"role": "system", "content": self._build_system_prompt()}]

        for msg in conversation:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        messages.append({"role": "user", "content": user_message})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._get_openai_tools(),
                tool_choice="auto",
                max_tokens=2048,
            )

            message = response.choices[0].message

            # Handle tool calls loop
            while message.tool_calls:
                messages.append(message)

                for tool_call in message.tool_calls:
                    func_name = tool_call.function.name
                    func_args = json.loads(tool_call.function.arguments)
                    result = await self._execute_tool(func_name, func_args)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })

                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self._get_openai_tools(),
                    tool_choice="auto",
                    max_tokens=2048,
                )
                message = response.choices[0].message

            return message.content or "I apologize, but I couldn't process your request."

        except Exception as e:
            print(f"Error in OpenAI chat: {e}")
            return "I'm having trouble right now. Please try again or contact support."

    async def _chat_anthropic(self, conversation: List[Dict], user_message: str) -> str:
        """Process chat using Anthropic API."""
        messages = []
        for msg in conversation:
            messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        messages.append({"role": "user", "content": user_message})

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=self._build_system_prompt(),
                tools=self.tools,
                messages=messages,
            )

            # Handle tool use loop
            while response.stop_reason == "tool_use":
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

                messages.append({"role": "assistant", "content": assistant_content})
                messages.append({"role": "user", "content": tool_results})

                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    system=self._build_system_prompt(),
                    tools=self.tools,
                    messages=messages,
                )

            for block in response.content:
                if hasattr(block, "text"):
                    return block.text

            return "I apologize, but I couldn't process your request. Please try again."

        except Exception as e:
            print(f"Error in Anthropic chat: {e}")
            return "I'm having trouble right now. Please try again or contact support."

    async def chat(self, messages: List[Dict[str, str]], user_message: str) -> str:
        """Process chat message with tool use."""

        # Mock mode for testing without API key
        if self.mock_mode:
            return self._get_mock_response(user_message)

        conversation = []
        for msg in messages[:-1]:
            conversation.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        if self.use_openai:
            return await self._chat_openai(conversation, user_message)
        else:
            return await self._chat_anthropic(conversation, user_message)

    def _get_mock_response(self, message: str) -> str:
        """Generate mock responses for testing without API key."""
        message_lower = message.lower().strip()
        name = self.customer.first_name or "there"

        # ==================== 0. ABUSIVE LANGUAGE - Check First (Highest Priority) ====================
        # English profanity and insults
        english_abuse = [
            "fuck", "shit", "damn", "ass", "bitch", "bastard", "idiot", "stupid",
            "moron", "dumb", "useless", "worthless", "pathetic", "incompetent",
            "crap", "suck", "sucks", "terrible", "horrible", "worst", "hate you",
            "screw you", "go to hell", "piss off", "shut up", "bullshit",
            "f*ck", "f**k", "sh*t", "a$$", "b*tch", "wtf", "stfu"
        ]
        # Arabic profanity and insults
        arabic_abuse = [
            "كلب", "حمار", "غبي", "أحمق", "تافه", "حقير", "وسخ", "زبالة",
            "خرا", "كس", "طيز", "عرص", "شرموط", "قحبة", "ابن الكلب",
            "يلعن", "اللعنة", "منيوك", "متخلف", "حيوان"
        ]
        # Threats
        threat_keywords = [
            "kill you", "beat you", "hurt you", "sue you", "lawyer", "court",
            "legal action", "destroy", "ruin", "attack", "police", "report you",
            "i will find you", "come to your office", "regret this",
            "سأقتلك", "سأضربك", "محامي", "قضية"
        ]

        if any(kw in message_lower for kw in threat_keywords):
            return """I understand you're very upset, and I'm sorry for whatever has caused this frustration.

However, I'm not able to continue this conversation if it includes threats. I genuinely want to help resolve your concerns.

**Please contact our customer service team directly:**
- Phone: +973 1700 0001
- Email: complaints@fixitpro.com

A customer service manager can address your concerns professionally and work toward a resolution. We take all complaints seriously."""

        if any(kw in message_lower for kw in english_abuse) or any(kw in message_lower for kw in arabic_abuse):
            return f"""I understand you're frustrated, {name}, and I sincerely apologize for any inconvenience you've experienced.

I want to help resolve this issue. Let me assist you properly:

**Immediate Options:**
1. I can check your service requests and escalate any issues
2. I can connect you with a customer service manager
3. You can call directly: +973 1700 0001

**To file a formal complaint:**
- Email: complaints@fixitpro.com
- Or visit 'Support' > 'File Complaint' in your dashboard

Please let me know what specific issue you're facing, and I'll do my best to help resolve it."""

        # ==================== 0.5 FRUSTRATED CUSTOMERS ====================
        frustration_keywords = [
            "frustrated", "frustrating", "annoyed", "annoying", "angry", "mad",
            "fed up", "sick of", "tired of", "had enough", "ridiculous",
            "unbelievable", "unacceptable", "outrageous", "disgusting",
            "waste of time", "wasting my time", "so slow", "too long",
            "still waiting", "keep waiting", "no response", "no reply",
            "ignored", "ignoring", "nobody cares", "don't care", "careless",
            "disappointed", "disappointing", "let down", "failed",
            "مستاء", "زعلان", "غاضب", "محبط", "خائب", "لا أحد يرد"
        ]

        if any(kw in message_lower for kw in frustration_keywords):
            return f"""I'm truly sorry to hear about your experience, {name}. Your frustration is completely understandable.

**Let me help you right now:**
1. Please share the details of your issue
2. I'll check on your service requests immediately
3. If needed, I'll escalate to a supervisor

**For immediate assistance:**
- Priority Line: +973 1700 0001
- Email: support@fixitpro.com

**Your satisfaction is important to us.** We take feedback seriously and want to make this right. What specific issue can I help resolve?"""

        # ==================== 0.7 OFF-TOPIC QUESTIONS ====================
        off_topic_keywords = [
            # Weather
            "weather", "rain", "sunny", "temperature", "forecast", "climate",
            # News & Politics
            "news", "politics", "election", "president", "government", "war",
            "trump", "biden", "parliament",
            # Sports
            "football", "soccer", "basketball", "cricket", "match", "game score",
            "world cup", "olympics", "team", "player",
            # Entertainment
            "movie", "film", "music", "song", "singer", "actor", "netflix",
            "youtube", "tiktok", "instagram", "celebrity",
            # Food & Recipes
            "recipe", "cook", "food", "restaurant", "cuisine", "dish",
            # General Knowledge
            "capital of", "who invented", "when was", "history of", "how many",
            "population", "distance", "tallest", "largest", "smallest",
            # Jokes & Fun
            "joke", "funny", "tell me a", "riddle", "poem", "story",
            # Other services
            "taxi", "uber", "food delivery", "order food", "flight", "hotel",
            "booking", "travel", "visa", "passport",
            # Random
            "meaning of life", "are you real", "are you human", "who created you",
            "what are you", "do you have feelings", "play music", "sing",
            # Time
            "what time", "what day", "what date", "time zone"
        ]

        # Check if the message is primarily off-topic (not mentioning our services)
        service_keywords = [
            "ac", "air condition", "plumb", "electric", "pest", "repair",
            "fix", "service", "request", "appointment", "invoice", "bill",
            "technician", "property", "address", "complaint", "price"
        ]

        is_off_topic = any(kw in message_lower for kw in off_topic_keywords)
        mentions_service = any(kw in message_lower for kw in service_keywords)

        if is_off_topic and not mentions_service:
            return f"""I appreciate your curiosity, {name}! However, I'm specialized in home service assistance for FixIT Pro.

**I can help you with:**
- 🔧 AC/HVAC repairs and installation
- 🚰 Plumbing services
- ⚡ Electrical work
- 🐛 Pest control
- 📋 Service request status
- 📅 Appointments and scheduling
- 💰 Billing and invoices

Is there anything related to home services I can assist you with today?

**Contact us:**
- Phone: +973 1700 0000
- Emergency: +973 1700 0001"""

        # ==================== 1. EMERGENCY - Check First (Highest Priority) ====================
        emergency_keywords = [
            "emergency", "urgent", "urgently", "immediately", "asap", "help!",
            "gas leak", "gas smell", "flooding", "flooded", "flood", "burst",
            "fire", "smoke", "sparking", "critical", "can't wait", "right now",
            "evacuate", "dangerous", "24/7", "طوارئ", "حالة طوارئ"
        ]
        if any(kw in message_lower for kw in emergency_keywords):
            return """⚠️ **EMERGENCY DETECTED**

Please take these immediate steps:
1. **Ensure your safety first** - evacuate if necessary
2. **Call our 24/7 emergency hotline: +973 1700 0000**
3. If there's a gas leak, evacuate immediately and call civil defense
4. For electrical emergencies, turn off the main breaker if safe

An emergency technician will be dispatched immediately. Stay safe!"""

        # ==================== 2. BUSINESS HOURS (Check before greeting) ====================
        hours_keywords = [
            "hour", "hours", "open", "close", "closing", "timing", "timings",
            "working hours", "business hours", "office hours", "when do you",
            "what time", "friday", "holiday", "أوقات العمل", "متى"
        ]
        if any(h in message_lower for h in hours_keywords):
            return """**FixIT Pro Operating Hours:**

**Regular Services:**
- Saturday - Thursday: 8:00 AM - 8:00 PM
- Friday: 2:00 PM - 8:00 PM

**Customer Support:**
- Saturday - Thursday: 8:00 AM - 10:00 PM
- Friday: 10:00 AM - 10:00 PM

**Emergency Services:** 24/7 ✅

**Holidays:** Limited hours (check website)

You can book appointments for any available time slot through your portal!"""

        # ==================== 3. SERVICES OFFERED (Check before greeting) ====================
        services_keywords = [
            "services", "service list", "what do you", "do you do", "do you offer",
            "do you provide", "can you", "available services", "list of services",
            "pest control", "cleaning", "maintenance", "repair", "install",
            "renovation", "painting", "carpentry", "appliance", "dishwasher",
            "خدمات"
        ]
        # Check if asking about services (not just AC/plumbing/electrical specific)
        if any(s in message_lower for s in services_keywords) and not any(x in message_lower for x in ["ac", "plumb", "electric", "water", "pipe"]):
            return """**FixIT Pro Services:**

**HVAC/AC Services:**
- AC Repair & Maintenance
- AC Installation
- Duct Cleaning
- Thermostat Installation

**Plumbing Services:**
- Leak Repair
- Drain Cleaning
- Water Heater Repair/Installation
- Pipe Installation

**Electrical Services:**
- Outlet/Switch Repair
- Lighting Installation
- Panel Upgrades
- Wiring Repairs

**Other Services:**
- Pest Control
- General Maintenance
- Appliance Repair

All services come with a satisfaction guarantee! Which service do you need?"""

        # ==================== 4. PRICING (Check before greeting) ====================
        pricing_keywords = [
            "price", "prices", "pricing", "cost", "costs", "rate", "rates",
            "fee", "fees", "charge", "charges", "how much", "quote", "estimate",
            "expensive", "cheap", "affordable", "minimum", "hourly", "كم السعر"
        ]
        if any(p in message_lower for p in pricing_keywords):
            return """**FixIT Pro Pricing Guide:**

**Service Call Fee:** 10 BHD (waived if you proceed with repair)

**Common Services:**
- AC Repair: Starting from 25 BHD
- AC Installation: Starting from 150 BHD
- Plumbing Repair: Starting from 15 BHD
- Electrical Repair: Starting from 20 BHD
- Pest Control: Starting from 35 BHD

**Weekend/Holiday Rate:** +20%
**Emergency Rate:** +50%

*Final quotes provided after on-site assessment. No hidden charges!*

Would you like a free estimate for your specific issue?"""

        # ==================== 5. CONTACT INFO (Check before greeting) ====================
        contact_keywords = [
            "phone number", "phone", "call", "contact", "email", "address",
            "office", "location", "reach", "whatsapp", "human", "agent",
            "speak to someone", "customer service", "support", "خدمة عملاء", "اتصال"
        ]
        if any(c in message_lower for c in contact_keywords):
            return """**Contact FixIT Pro:**

**Phone:**
- Main Line: +973 1700 0000
- Emergency: +973 1700 0001
- WhatsApp: +973 3700 0000

**Email:**
- General: info@fixitpro.com
- Support: support@fixitpro.com
- Complaints: complaints@fixitpro.com

**Office Address:**
Building 123, Road 456
Manama, Bahrain

**Online:** www.fixitpro.com

Would you like me to connect you with a customer service agent?"""

        # ==================== 6. THANK YOU / GOODBYE ====================
        thanks_keywords = [
            "thank you", "thanks", "thank", "appreciate", "grateful",
            "goodbye", "bye", "see you", "that's all", "thats all", "all i needed",
            "have a nice day", "take care", "شكرا", "مع السلامة"
        ]
        if any(t in message_lower for t in thanks_keywords):
            return f"""You're welcome, {name}! Thank you for using FixIT Pro.

If you need any further assistance, feel free to reach out anytime. We're here 24/7 for emergencies and during business hours for regular inquiries.

Have a great day! 👋"""

        # ==================== 7. COMPLAINTS ====================
        complaint_keywords = [
            "complaint", "complain", "not satisfied", "dissatisfied", "disappointed",
            "unhappy", "terrible", "horrible", "awful", "worst", "unacceptable",
            "rude", "unprofessional", "poor quality", "bad service", "speak to manager",
            "talk to manager", "supervisor", "refund", "compensation", "didn't show up"
        ]
        if any(c in message_lower for c in complaint_keywords):
            return """I'm sorry to hear you're not satisfied with our service. Your feedback is important to us.

**To file a complaint:**
1. Click 'Support' in your dashboard
2. Select 'File Complaint'
3. Describe your issue in detail

**Or contact us directly:**
- Phone: +973 1700 0001
- Email: complaints@fixitpro.com

A customer service manager will review your case within 24 hours. We sincerely apologize for any inconvenience."""

        # ==================== 8. FEEDBACK / REVIEWS ====================
        feedback_keywords = [
            "feedback", "review", "rate", "rating", "stars", "recommend",
            "excellent", "great service", "good job", "well done", "amazing",
            "professional", "satisfied", "happy with"
        ]
        if any(f in message_lower for f in feedback_keywords):
            return """Thank you for your feedback! We appreciate you taking the time to share your experience.

**To leave a review:**
1. Go to 'My Service History' in your dashboard
2. Click on the completed service
3. Click 'Leave Review' and rate your experience

Your feedback helps us improve and helps other customers make informed decisions. Thank you for choosing FixIT Pro!"""

        # ==================== 9. GREETINGS (After specific checks) ====================
        greeting_keywords = [
            "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
            "howdy", "greetings", "hiya", "what's up", "whats up", "yo", "sup",
            "anyone there", "مرحبا", "السلام عليكم", "صباح الخير", "مساء الخير"
        ]
        # Only match greeting if it's a simple greeting (less than 20 chars or starts with greeting)
        is_simple_greeting = len(message_lower) < 25 or any(message_lower.startswith(g) for g in greeting_keywords[:6])
        if is_simple_greeting and any(g in message_lower for g in greeting_keywords):
            return f"""Hello {name}! Welcome to FixIT Pro customer support. How can I assist you today?

I can help you with:
- Checking service request status
- Viewing upcoming appointments
- Registering your property
- Creating new service requests
- Answering questions about our services

What would you like help with?"""

        # ==================== 10. SCHEDULING / APPOINTMENTS ====================
        scheduling_keywords = [
            "schedule", "appointment", "book", "booking", "reschedule", "cancel",
            "available", "slot", "calendar", "tomorrow", "next week", "weekend",
            "earlier", "later", "morning", "afternoon", "evening", "confirm",
            "when can", "come earlier", "موعد", "احجز"
        ]
        if any(s in message_lower for s in scheduling_keywords):
            return """I can help with scheduling appointments!

**Your Upcoming Appointments:**
- Nov 28, 10:00 AM - AC Repair (Technician: John D.)

**To manage appointments:**
1. Go to 'My Appointments' in your dashboard
2. Click 'Schedule New' to book a new appointment
3. Click on existing appointment to reschedule or cancel

**Available time slots:**
- Tomorrow: 9 AM, 11 AM, 2 PM, 4 PM
- This week: Multiple slots available

Would you like to schedule a new appointment or modify an existing one?"""

        # ==================== 7. INVOICES / PAYMENTS ====================
        invoice_keywords = [
            "invoice", "invoices", "bill", "bills", "payment", "pay", "paid",
            "owe", "balance", "outstanding", "receipt", "credit card", "online",
            "due", "billing", "charge", "فواتير", "دفع"
        ]
        if any(i in message_lower for i in invoice_keywords):
            return """Here's your billing summary:

**Pending Invoices:**
- INV-2024-001: AC Repair - 45 BHD (Due: Dec 5)

**Payment Methods:**
- Credit/Debit Card (Visa, Mastercard)
- Bank Transfer
- Cash on Service
- Online Payment Portal

**To pay online:**
1. Go to 'My Invoices' in your dashboard
2. Click 'Pay Now' on the invoice
3. Choose your payment method

Would you like me to email you a copy of your invoice?"""

        # ==================== 12. WARRANTY / GUARANTEE ====================
        warranty_keywords = [
            "warranty", "guarantee", "guaranteed", "covered", "coverage",
            "breaks again", "fixed again", "re-service", "money back",
            "parts warranty", "labor warranty", "ضمان"
        ]
        if any(w in message_lower for w in warranty_keywords):
            return """**FixIT Pro Warranty & Guarantee:**

**Service Warranty:**
- 30-day labor warranty on all repairs
- 90-day warranty on parts we supply
- Free re-service if issue recurs within warranty period

**Satisfaction Guarantee:**
- Not satisfied? We'll make it right or refund your service fee
- No questions asked within 7 days

**Extended Warranty:**
- Available for AC installations (1-3 years)
- Available for water heater installations

To claim warranty, simply contact us with your service ID and we'll arrange a follow-up visit."""

        # ==================== 13. ACCOUNT / PROFILE ====================
        account_keywords = [
            "account", "profile", "password", "reset password", "change password",
            "my details", "my information", "delete account", "حساب"
        ]
        if any(a in message_lower for a in account_keywords):
            return f"""**Your Account: {name}**

To manage your account settings:
1. Click on your profile icon (top right)
2. Select 'Account Settings'

**Available options:**
- Update personal information
- Change password
- Update contact details
- Manage notification preferences
- View service history

For security changes (password, email), you'll receive a verification code.

Need help with a specific account change?"""

        # ==================== 14. STATUS INQUIRIES ====================
        status_keywords = [
            "status", "track", "tracking", "where is", "progress", "update",
            "my request", "my service", "sr-", "ticket", "pending", "waiting",
            "assigned", "technician", "eta", "arrive", "coming", "ما حالة"
        ]
        if any(s in message_lower for s in status_keywords):
            return """**Your Service Requests:**

**In Progress:**
📋 SR-001: AC Repair
   - Status: Technician Assigned
   - Technician: John D.
   - Scheduled: Tomorrow, 10:00 AM
   - ETA: On schedule

**Completed Recently:**
✅ SR-002: Plumbing Issue
   - Completed: Nov 22, 2024
   - Rating: ⭐⭐⭐⭐⭐

**To view all requests:**
Go to 'My Requests' in your dashboard.

Would you like more details about any specific request?"""

        # ==================== 15. AC/HVAC ISSUES ====================
        ac_keywords = [
            "ac", "a/c", "a.c", "air condition", "aircon", "hvac", "cooling",
            "not cooling", "cold air", "hot air", "compressor", "thermostat",
            "split", "window unit", "central air", "duct", "filter", "freezing",
            "gas refill", "freon", "refrigerant", "المكيف", "تكييف"
        ]
        if any(kw in message_lower for kw in ac_keywords):
            return """I understand you're having an AC/HVAC issue.

**Common AC Problems We Fix:**
- Not cooling properly
- Making unusual noises
- Leaking water
- Not turning on
- Bad odor
- Remote issues

**To create a service request:**
1. Click 'New Request' in your dashboard
2. Select 'AC/HVAC' as service type
3. Describe your issue and upload photos if possible

**For immediate assistance:**
Call: +973 1700 0000

Would you like me to check your existing AC-related requests?"""

        # ==================== 16. PLUMBING ISSUES ====================
        plumbing_keywords = [
            "plumb", "plumber", "water", "leak", "leaking", "leaky", "pipe",
            "toilet", "sink", "drain", "clog", "clogged", "blocked", "faucet",
            "tap", "shower", "bathtub", "water heater", "heater", "hot water",
            "pressure", "sewer", "septic", "pump", "tank", "overflow",
            "burst", "running", "drip", "تسريب", "مياه", "سباكة"
        ]
        if any(kw in message_lower for kw in plumbing_keywords):
            return """I can help with your plumbing issue!

**Common Plumbing Services:**
- Leak detection & repair
- Drain cleaning & unclogging
- Toilet repair
- Faucet/tap replacement
- Water heater service
- Pipe installation

**For Emergency Leaks/Flooding:**
🚨 Call immediately: +973 1700 0001
Turn off main water valve if possible

**To create a service request:**
1. Click 'New Request' in your dashboard
2. Select 'Plumbing' as service type
3. Describe the issue with location

Would you like me to check your existing plumbing requests?"""

        # ==================== 17. ELECTRICAL ISSUES ====================
        electrical_keywords = [
            "electric", "electrical", "electrician", "power", "outlet", "socket",
            "switch", "light", "lighting", "circuit", "breaker", "panel", "wire",
            "wiring", "spark", "sparking", "fan", "ceiling fan", "chandelier",
            "doorbell", "dimmer", "voltage", "outage", "generator", "ev charger",
            "smoke detector", "كهرباء"
        ]
        if any(kw in message_lower for kw in electrical_keywords):
            return """I can help with your electrical issue!

**Safety First!** ⚠️
- If you see sparks or smell burning, turn off the main breaker
- Do not touch exposed wires
- For emergencies, call: +973 1700 0001

**Common Electrical Services:**
- Outlet/switch repair & installation
- Lighting installation
- Ceiling fan installation
- Circuit breaker issues
- Panel upgrades
- Wiring repairs

**To create a service request:**
1. Click 'New Request' in your dashboard
2. Select 'Electrical' as service type
3. Describe the issue and location

Would you like me to check your existing electrical requests?"""

        # ==================== 18. ARABIC GENERAL ====================
        arabic_keywords = ["أحتاج", "ساعدة", "مساعدة", "طلب", "خدمة"]
        if any(a in message_lower for a in arabic_keywords):
            return """مرحباً بك في خدمة عملاء FixIT Pro!

كيف يمكنني مساعدتك اليوم؟

**خدماتنا:**
- إصلاح وصيانة التكييف
- خدمات السباكة
- الأعمال الكهربائية
- مكافحة الحشرات

**للطوارئ:** +973 1700 0001

يرجى وصف مشكلتك بالتفصيل."""

        # ==================== 19. PROPERTY / ADDRESS ====================
        property_keywords = [
            "property", "properties", "address", "flat", "building", "road", "block",
            "area", "register property", "add property", "my property", "my address",
            "home address", "where i live", "mahooz", "juffair", "seef", "manama",
            "adliya", "hoora", "gudaibiya", "zinj", "عقار", "عنوان"
        ]
        if any(p in message_lower for p in property_keywords):
            return f"""I can help you with property registration, {name}!

**Property Address Format (Bahrain):**
`Flat-Building-Road-Block-Area`

**Example:** `1-1458-3435-334-Mahooz`
- **Flat:** Your unit/apartment number
- **Building:** Building number
- **Road:** Road number
- **Block:** Block number
- **Area:** Area name (e.g., Mahooz, Juffair, Seef)

**To register your property:**
1. Provide your full address in the format above
2. Or tell me each part separately and I'll help you

**Common Areas in Bahrain:**
Mahooz, Juffair, Seef, Manama, Adliya, Hoora, Gudaibiya, Zinj, Saar, Riffa, Muharraq

Would you like to register a new property? Please share your address details."""

        # ==================== 20. HELP / GENERAL ====================
        help_keywords = ["help", "assist", "support", "need help", "can you help"]
        if any(h in message_lower for h in help_keywords):
            return f"""Of course, {name}! I'm here to help.

**I can assist you with:**

📋 **Service Requests**
- Check status of your requests
- Create new service request

🏠 **Properties**
- Register your property
- View registered properties

📅 **Appointments**
- View upcoming appointments
- Schedule, reschedule, or cancel

💰 **Billing**
- View invoices
- Payment options

🔧 **Services**
- AC/HVAC, Plumbing, Electrical
- Pricing information

🆘 **Emergency**
- 24/7 hotline: +973 1700 0001

What would you like help with?"""

        # ==================== DEFAULT RESPONSE ====================
        return f"""Thank you for your message, {name}! I'm the FixIT Pro virtual assistant.

I can help you with:
- 🔧 **Service Requests** - AC, Plumbing, Electrical
- 🏠 **Properties** - Register your property address
- 📋 **Request Status** - Track your service requests
- 📅 **Appointments** - Schedule, reschedule, cancel
- 💰 **Billing** - Invoices and payments
- ❓ **General Info** - Hours, pricing, services

**For emergencies:** Call +973 1700 0001

Please tell me more about what you need, or choose from the options above!"""
