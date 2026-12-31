"""Bind the analysis deadline and screening cancellation to one /analyze lifetime."""
import asyncio
import logging
import threading
from time import monotonic
from src.analysis_budget import analysis_deadline
from starlette.responses import JSONResponse

from src.hand_skin_parallel import request_cancelled
from src.hand_skin_screen import request_receipts


logger = logging.getLogger(__name__)


def _report_cancelled_request_result(task):
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.error("Analysis failed after the request ended (%s)", type(error).__name__)


class HandSkinMiddleware:
    def __init__(self, app, timeout_seconds=120.):
        self.app = app
        self.timeout_seconds = min(120., max(.001, timeout_seconds))

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') != '/analyze':
            return await self.app(scope, receive, send)
        cancelled = threading.Event()
        token = request_cancelled.set(cancelled)
        receipt_token = request_receipts.set({})
        deadline_token = analysis_deadline.set(monotonic() + self.timeout_seconds)
        response_started = False
        response_open = True

        async def bounded_send(message):
            nonlocal response_started
            if not response_open:
                raise asyncio.CancelledError
            if message['type'] == 'http.response.start':
                response_started = True
            await send(message)

        inbox = asyncio.Queue(maxsize=1)

        async def pump():
            # One receive reader; preserve multipart streaming/backpressure.
            try:
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        cancelled.set()
                        await inbox.put(message)
                        return
                    await inbox.put(message)
            except Exception:
                cancelled.set()
                await inbox.put({'type': 'http.disconnect'})

        receive_task = asyncio.create_task(pump())
        application = asyncio.create_task(self.app(scope, inbox.get, bounded_send))
        completed = set()
        try:
            # A sync endpoint can defer task cancellation until its thread
            # returns. Wait for either completion or the deadline, not both.
            completed, _ = await asyncio.wait((application,), timeout=self.timeout_seconds)
            if completed:
                return application.result()
        finally:
            response_open = False
            cancelled.set()
            if not completed:
                application.add_done_callback(_report_cancelled_request_result)
                application.cancel()
            receive_task.cancel()
            await asyncio.gather(receive_task, return_exceptions=True)
            analysis_deadline.reset(deadline_token)
            request_receipts.reset(receipt_token)
            request_cancelled.reset(token)

        if not response_started:
            await JSONResponse(status_code=504, content={"detail": {
                "code": "ANALYSIS_TIMEOUT", "message": "분석 제한 시간(120초)을 초과했습니다."}})(scope, receive, send)
