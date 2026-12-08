"""Independent demo router/app factory; NEVER registered in production main.py.

Caller supplies an offline WorkflowAPIService. No default production dependencies,
no authenticated user resources, no Agent/Graph/database construction here.
"""
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from models.workflow_api_schema import WorkflowChatRequest, WorkflowChatResponse
from models.workflow_trace import WorkflowTrace
from services.workflow_api_service import WorkflowAPIService

router = APIRouter(tags=['isolated-workflow-demo'])


def get_workflow_api_service(request: Request) -> WorkflowAPIService:
    service = getattr(request.app.state, 'workflow_api_service', None)
    if not isinstance(service, WorkflowAPIService):
        raise HTTPException(503, detail='WORKFLOW_SERVICE_NOT_INJECTED')
    return service


@router.post('/workflow/chat', response_model=WorkflowChatResponse,
             responses={422:{'model':WorkflowChatResponse}, 503:{'model':WorkflowChatResponse}})
async def workflow_chat(payload: WorkflowChatRequest, response: Response,
        service: Annotated[WorkflowAPIService, Depends(get_workflow_api_service)]) -> WorkflowChatResponse:
    result = await service.chat(payload)
    if result.status == 'failure':
        response.status_code = 503
    return result


def create_workflow_chat_app(service: WorkflowAPIService | None = None) -> FastAPI:
    """Separate loopback demo app; missing injection fails closed with 503.

    Not a production entry point or IAM boundary. Only supply synthetic/offline
    dependencies; never bind this unauthenticated demo to public infrastructure.
    """
    if service is not None and not isinstance(service, WorkflowAPIService):
        raise TypeError('WORKFLOW_API_SERVICE_REQUIRED')
    app = FastAPI(title='Isolated Workflow Chat Demo')
    app.state.workflow_api_service = service
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Do not echo invalid query/user_id, schema input, traceback or credentials.
        result = WorkflowChatResponse(success=False, status='failure', error_code='QUERY_ERROR',
            trace=WorkflowTrace(status='failure', error_stage='QUERY'))
        return JSONResponse(status_code=422, content=result.model_dump(mode='json'))

    @app.exception_handler(HTTPException)
    async def unavailable(request, exc):
        result = WorkflowChatResponse(success=False, status='failure', error_code='WORKFLOW_ERROR',
            trace=WorkflowTrace(status='failure', error_stage='WORKFLOW'))
        return JSONResponse(status_code=exc.status_code, content=result.model_dump(mode='json'))

    return app
