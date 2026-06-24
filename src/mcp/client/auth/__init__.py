"""OAuth2 Authentication implementation for HTTPX.

Implements authorization code flow with PKCE and automatic token refresh.
"""

from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError, OAuthTokenError
from mcp.client.auth.oauth2 import (
    OAuthAuthorizationRedirect,
    OAuthClientProvider,
    PKCEParameters,
    TokenStorage,
    build_authorization_code_token_request,
    build_authorization_redirect,
)
from mcp.shared.auth import AuthorizationCodeResult

__all__ = [
    "AuthorizationCodeResult",
    "OAuthAuthorizationRedirect",
    "OAuthClientProvider",
    "OAuthFlowError",
    "OAuthRegistrationError",
    "OAuthTokenError",
    "PKCEParameters",
    "TokenStorage",
    "build_authorization_code_token_request",
    "build_authorization_redirect",
]
