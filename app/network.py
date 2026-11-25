"""Tell a network failure apart from a bug in our own code.

Kept in its own file with no imports from the app, because both the model providers and
the embedder need it, and importing one from the other would go in a circle.
"""

# Network failures of the HTTP libraries under the SDKs. Matched by name, so this file does
# not import them. Errors such as an unsupported URL are our mistake and are left out.
_HTTP_LIBRARIES = frozenset({"httpx", "httpx2"})
_NETWORK_ERRORS = frozenset(
    {"TimeoutException", "NetworkError", "RemoteProtocolError", "ProxyError"}
)


def is_network_error(exc: Exception) -> bool:
    """True when the provider could not be reached or the connection broke or timed out."""
    if isinstance(exc, ConnectionError | TimeoutError):
        return True
    return any(
        cls.__module__.split(".")[0] in _HTTP_LIBRARIES and cls.__name__ in _NETWORK_ERRORS
        for cls in type(exc).__mro__
    )
