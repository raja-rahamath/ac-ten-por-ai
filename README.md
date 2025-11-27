# ac-ten-portal-ai

Customer Portal AI Bot for authenticated customers.

## Overview

AI chatbot for the customer portal that:
- Answers questions about customer's service requests
- Shows invoice and payment status
- Displays appointment details
- Requires JWT authentication

## Port

- **8003** (Development)

## Tech Stack

- Python + FastAPI
- Anthropic Claude API
- JWT Authentication
- Tool-based data fetching

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.main
```

## Related Repos

| Repo | Description |
|------|-------------|
| ac-ten-web | Customer Portal UI |
| ac-ten-api | Tenant API |
