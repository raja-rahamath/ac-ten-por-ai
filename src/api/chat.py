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
        return CustomerContext(
            id=payload.get("id"),
            tenant_id=payload.get("tenant_id"),
            email=payload.get("email"),
            first_name=payload.get("first_name", ""),
            last_name=payload.get("last_name", ""),
        )
    except JWTError as e:
        raise HTTPException(status_code=401, detail="Invalid token")


async def fetch_customer_data(customer: CustomerContext, data_type: str) -> dict:
    """Fetch customer data from Tenant API."""
    async with httpx.AsyncClient() as client:
        try:
            # This would call the tenant API with proper authentication
            # For now, return mock data
            if data_type == "service_requests":
                return {
                    "requests": [
                        {
                            "id": "SR-001",
                            "title": "AC Repair",
                            "status": "In Progress",
                            "created_at": "2024-11-25",
                            "scheduled_date": "2024-11-28",
                        },
                        {
                            "id": "SR-002",
                            "title": "Plumbing Issue",
                            "status": "Completed",
                            "created_at": "2024-11-20",
                            "completed_at": "2024-11-22",
                        },
                    ]
                }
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
):
    """Handle authenticated customer chat."""

    session_id = request.session_id or str(uuid.uuid4())

    if session_id not in sessions:
        sessions[session_id] = {
            "messages": [],
            "customer_id": customer.id,
            "tenant_id": customer.tenant_id,
            "language": request.language,
        }

    session = sessions[session_id]

    # Verify session belongs to this customer
    if session["customer_id"] != customer.id:
        raise HTTPException(status_code=403, detail="Session access denied")

    # Add user message
    session["messages"].append({
        "role": "user",
        "content": request.message,
    })

    # Create agent with customer context and tools
    agent = PortalAgent(
        customer=customer,
        language=request.language,
        fetch_data_callback=fetch_customer_data,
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
