"""Sanitize server transport logs independently of business log fields."""
import logging
import re


class SafeAccessLog(logging.Filter):
    def filter(self, record):
        # Uvicorn access logger passes client, method, URI, version, status.
        if isinstance(record.args, tuple) and len(record.args) == 5:
            _, method, uri, version, status = record.args
            path = str(uri).split("?", 1)[0].split("#", 1)[0]
            if re.fullmatch(r"/api/v1/users/[^/]+/memory", path):
                path = "/api/v1/users/{user_id}/memory"
            elif re.fullmatch(r"/api/v1/users/[^/]+/sessions/[^/]+", path):
                path = "/api/v1/users/{user_id}/sessions/{session_id}"
            elif re.fullmatch(r"/api/v1/experiments/[^/]+/outcome", path):
                path = "/api/v1/experiments/{experiment_id}/outcome"
            elif path not in {"/health", "/docs", "/redoc", "/openapi.json",
                "/api/v1/recommend", "/api/v1/recommend/graph", "/api/v1/orders",
                "/api/v1/behavior-events", "/api/v1/feedback",
                "/api/v1/metrics", "/api/v1/experiments"}:
                path = "<unmatched-route>"
            record.args = ("<client>", method, path, version, status)
        return True


class SafeServerErrorLog(logging.Filter):
    def filter(self, record):
        if record.exc_info:
            # The API handler already logs source locations safely. A server
            # traceback would otherwise append exception values / request data.
            record.msg = "Server failure: %s"
            record.args = (record.exc_info[0].__name__,)
            record.exc_info = None
            record.exc_text = None
        return True


def install_transport_log_boundaries():
    for name, filter_type in (("uvicorn.access", SafeAccessLog),
                              ("uvicorn.error", SafeServerErrorLog)):
        logger = logging.getLogger(name)
        if not any(isinstance(f, filter_type) for f in logger.filters):
            logger.addFilter(filter_type())
    # SDK debug diagnostics can include request bodies. No production wire dumps.
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
