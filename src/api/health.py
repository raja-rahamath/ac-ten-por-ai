from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "agentcare-portal-ai",
        "version": "1.0.0",
    }
