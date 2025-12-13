from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel
from typing import Optional, List
import uuid
import httpx
from jose import jwt, JWTError

from src.config import settings
from src.core.agent import PortalAgent

router = APIRouter()

# In-memory session storage (use Redis in production)
sessions: dict = {}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    language: str = "en"


class ChatResponse(BaseModel):
    session_id: str
    message: str


class CustomerContext(BaseModel):
    id: str
    tenant_id: str
    email: str
    first_name: str
    last_name: str


async def get_current_customer(authorization: str = Header(...)) -> CustomerContext:
    """Validate JWT and extract customer context."""
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization header")

    token = authorization.split(" ")[1]

    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        # JWT from ac-ten-api uses 'userId' not 'id', and doesn't have tenant_id, first_name, last_name
        return CustomerContext(
            id=payload.get("userId", payload.get("id", "")),
            tenant_id=payload.get("tenant_id", "default"),
            email=payload.get("email", ""),
            first_name=payload.get("first_name", ""),
            last_name=payload.get("last_name", ""),
        )
    except JWTError as e:
        print(f"JWT decode error: {e}")
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")


async def fetch_customer_data(customer: CustomerContext, data_type: str, action_data: dict = None, token: str = None) -> dict:
    """Fetch customer data from Tenant API."""
    async with httpx.AsyncClient() as client:
        try:
            headers = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"

            # Property-related operations call real API
            if data_type == "properties":
                try:
                    response = await client.get(
                        f"{settings.tenant_api_url}/api/v1/customer/auth/properties",
                        headers=headers,
                        timeout=10.0,
                    )
                    if response.status_code == 200:
                        return response.json().get("data", [])
                    return {"error": f"Failed to fetch properties: {response.status_code}"}
                except Exception as e:
                    print(f"Error fetching properties: {e}")
                    return {"properties": [], "error": str(e)}

            elif data_type == "register_property":
                try:
                    response = await client.post(
                        f"{settings.tenant_api_url}/api/v1/customer/auth/properties",
                        headers=headers,
                        json=action_data,
                        timeout=10.0,
                    )
                    if response.status_code == 201:
                        return response.json().get("data", {})
                    error_data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {"error": response.text}
                    return {"error": error_data.get("message", error_data.get("error", f"Failed: {response.status_code}"))}
                except Exception as e:
                    print(f"Error registering property: {e}")
                    return {"error": str(e)}

            elif data_type == "areas":
                try:
                    search = action_data.get("search", "") if action_data else ""
                    response = await client.get(
                        f"{settings.tenant_api_url}/api/v1/customer/auth/areas",
                        headers=headers,
                        params={"search": search} if search else {},
                        timeout=10.0,
                    )
                    if response.status_code == 200:
                        return response.json().get("data", [])
                    return {"areas": [], "error": f"Failed to fetch areas: {response.status_code}"}
                except Exception as e:
                    print(f"Error fetching areas: {e}")
                    return {"areas": [], "error": str(e)}

            elif data_type == "create_service_request":
                try:
                    # Map category to service type ID
                    category_mapping = {
                        "electrical": "electrical",
                        "plumbing": "plumbing",
                        "ac_hvac": "ac_hvac",
                        "pest_control": "pest_control",
                        "general_maintenance": "general_maintenance",
                    }

                    request_data = {
                        "propertyId": action_data.get("propertyId"),
                        "serviceType": category_mapping.get(action_data.get("category"), "general_maintenance"),
                        "title": action_data.get("title"),
                        "description": action_data.get("description"),
                        "priority": action_data.get("priority", "normal"),
                    }

                    response = await client.post(
                        f"{settings.tenant_api_url}/api/v1/customer/auth/service-requests",
                        headers=headers,
                        json=request_data,
                        timeout=10.0,
                    )

                    if response.status_code in [200, 201]:
                        data = response.json().get("data", {})
                        return {
                            "success": True,
                            "request_number": data.get("requestNumber", data.get("id", "N/A")),
                            "id": data.get("id"),
                            "status": data.get("status", "pending"),
                            "message": f"Service request created successfully. Request number: {data.get('requestNumber', data.get('id', 'N/A'))}"
                        }

                    error_data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {"error": response.text}
                    return {
                        "success": False,
                        "error": error_data.get("message", error_data.get("error", f"Failed to create service request: {response.status_code}"))
                    }
                except Exception as e:
                    print(f"Error creating service request: {e}")
                    return {"success": False, "error": str(e)}

            # Mock data for other types (existing functionality)
            if data_type == "service_requests":
                return {
                    "requests": [
                        {
                            "id": "SR-00001",
                            "title": "AC Repair",
                            "status": "In Progress",
                            "created_at": "2024-11-25",
                            "scheduled_date": "2024-11-28",
                        },
                        {
                            "id": "SR-00002",
                            "title": "Plumbing Issue",
                            "status": "Completed",
                            "created_at": "2024-11-20",
                            "completed_at": "2024-11-22",
                        },
                    ]
                }
            elif data_type == "service_request_by_number":
                # Look up a specific service request by number
                request_number = action_data.get("requestNumber", "") if action_data else ""
                # Mock data - search within existing requests
                mock_requests = {
                    "SR-00001": {
                        "id": "SR-00001",
                        "title": "AC Repair",
                        "status": "In Progress",
                        "created_at": "2024-11-25",
                        "scheduled_date": "2024-11-28",
                        "description": "Air conditioning unit not cooling properly",
                        "technician": "Ahmed K.",
                    },
                    "SR-00002": {
                        "id": "SR-00002",
                        "title": "Plumbing Issue",
                        "status": "Completed",
                        "created_at": "2024-11-20",
                        "completed_at": "2024-11-22",
                        "description": "Leaky faucet in kitchen",
                        "technician": "Mohammed S.",
                    },
                    "SR-00015": {
                        "id": "SR-00015",
                        "title": "Electrical Issue",
                        "status": "Pending",
                        "created_at": "2024-12-10",
                        "scheduled_date": "2024-12-15",
                        "description": "Power outlet not working in bedroom",
                        "technician": "Not yet assigned",
                    },
                }
                if request_number in mock_requests:
                    return {"success": True, "request": mock_requests[request_number]}
                else:
                    return {"success": False, "error": f"No service request found with number {request_number}"}
            elif data_type == "invoices":
                return {
                    "invoices": [
                        {
                            "id": "INV-001",
                            "amount": 150.00,
                            "status": "Paid",
                            "date": "2024-11-22",
                        },
                    ]
                }
            elif data_type == "appointments":
                return {
                    "appointments": [
                        {
                            "id": "APT-001",
                            "service": "AC Repair",
                            "date": "2024-11-28",
                            "time": "10:00 AM - 12:00 PM",
                            "technician": "John D.",
                        },
                    ]
                }
            return {}
        except Exception as e:
            print(f"Error fetching customer data: {e}")
            return {}


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    customer: CustomerContext = Depends(get_current_customer),
    authorization: str = Header(...),
):
    """Handle authenticated customer chat."""

    session_id = request.session_id or str(uuid.uuid4())
    token = authorization.split(" ")[1] if authorization.startswith("Bearer ") else ""

    if session_id not in sessions:
        sessions[session_id] = {
            "messages": [],
            "customer_id": customer.id,
            "tenant_id": customer.tenant_id,
            "language": request.language,
            "token": token,
        }
    else:
        # Update token in case it was refreshed
        sessions[session_id]["token"] = token

    session = sessions[session_id]

    # Verify session belongs to this customer
    if session["customer_id"] != customer.id:
        raise HTTPException(status_code=403, detail="Session access denied")

    # Add user message
    session["messages"].append({
        "role": "user",
        "content": request.message,
    })

    # Create callback that includes token
    async def fetch_with_token(cust, data_type, action_data=None):
        return await fetch_customer_data(cust, data_type, action_data, session["token"])

    # Create agent with customer context and tools
    agent = PortalAgent(
        customer=customer,
        language=request.language,
        fetch_data_callback=fetch_with_token,
    )

    response = await agent.chat(
        messages=session["messages"],
        user_message=request.message,
    )

    # Add response
    session["messages"].append({
        "role": "assistant",
        "content": response,
    })

    return ChatResponse(
        session_id=session_id,
        message=response,
    )


@router.get("/session/{session_id}")
async def get_session(
    session_id: str,
    customer: CustomerContext = Depends(get_current_customer),
):
    """Get chat session history."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    if session["customer_id"] != customer.id:
        raise HTTPException(status_code=403, detail="Access denied")

    return {
        "session_id": session_id,
        "messages": session["messages"],
    }
