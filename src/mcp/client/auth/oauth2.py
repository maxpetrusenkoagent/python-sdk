"""OAuth2 Authentication implementation for httpx2.

Implements authorization code flow with PKCE and automatic token refresh.
"""

import base64
import hashlib
import logging
import secrets
import string
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, get_args
from urllib.parse import quote, urlencode, urljoin, urlparse

import anyio
import httpx2
from mcp_types.version import is_version_at_least
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError, OAuthTokenError
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_client_info_from_metadata_url,
    create_client_registration_request,
    create_oauth_metadata_request,
    credentials_match_issuer,
    extract_field_from_www_auth,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
    get_client_metadata_scopes,
    handle_auth_metadata_response,
    handle_protected_resource_response,
    handle_registration_response,
    handle_token_response_scopes,
    is_valid_client_metadata_url,
    issuers_match,
    should_use_client_metadata_url,
    union_scopes,
    validate_authorization_response_iss,
    validate_metadata_issuer,
)
from mcp.shared._httpx_utils import RedirectAwareAuth, redirect_note
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
    TokenEndpointAuthMethod,
)
from mcp.shared.auth_utils import (
    calculate_token_expiry,
    check_resource_allowed,
    resource_url_from_server_url,
)
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER

logger = logging.getLogger(__name__)

# Methods a registered client's record may carry without a token request being an error,
# derived from the set the SDK is willing to request so the two cannot drift. `None`/"none"
# send no client secret. `private_key_jwt` sends none from here either: only
# `PrivateKeyJWTOAuthProvider` signs the assertion, and only in its client-credentials
# exchange, so its inherited refresh path must pass through here without raising - a refresh
# the server then rejects falls back to a fresh client-credentials exchange, which signs.
# Anything else is a method no client here can apply.
_KNOWN_TOKEN_ENDPOINT_AUTH_METHODS: tuple[str | None, ...] = (None, *get_args(TokenEndpointAuthMethod))

# Methods that authenticate the token request with the minted `client_secret`; a
# registration assigning one is only usable if the server issued that secret.
_SECRET_TOKEN_ENDPOINT_AUTH_METHODS = ("client_secret_post", "client_secret_basic")

# Methods a registration completed by the authorization-code flow can act on. That flow
# authenticates the token request with the minted client secret (or nothing); it holds no key
# to sign a `private_key_jwt` assertion, so a server assigning that method has registered a
# client this flow cannot use. `PrivateKeyJWTOAuthProvider` never registers dynamically.
_REGISTRATION_USABLE_TOKEN_ENDPOINT_AUTH_METHODS: tuple[str | None, ...] = tuple(
    method for method in _KNOWN_TOKEN_ENDPOINT_AUTH_METHODS if method != "private_key_jwt"
)


def check_registration_usable(client_info: OAuthClientInformationFull) -> None:
    """Confirm a registration this flow completed is one it can act on.

    RFC 7591 §3.2.1 lets the authorization server replace requested metadata and leaves it to
    the client to "check the values in the response to determine if the registration is
    sufficient for use". Two substitutions make the minted credentials unusable, and both are
    judged here - before the record is persisted or any interactive authorization begins -
    rather than surfacing later as an opaque failure at the token endpoint: a token-endpoint
    auth method the authorization-code flow cannot apply (one it does not implement, or
    `private_key_jwt`, whose assertion this flow has no key to sign), and a secret-based
    method the flow could apply but for which the server issued no `client_secret`.

    Raises:
        OAuthRegistrationError: The server registered the client with a
            `token_endpoint_auth_method` this flow cannot apply, or with a secret-based
            method but no `client_secret`.
    """
    method = client_info.token_endpoint_auth_method
    if method not in _REGISTRATION_USABLE_TOKEN_ENDPOINT_AUTH_METHODS:
        raise OAuthRegistrationError(
            f"Authorization server registered the client with unsupported token_endpoint_auth_method {method!r}"
        )
    if method in _SECRET_TOKEN_ENDPOINT_AUTH_METHODS and client_info.client_secret is None:
        raise OAuthRegistrationError(
            f"Authorization server registered the client for {method!r} but issued no client_secret"
        )


class PKCEParameters(BaseModel):
    """PKCE (Proof Key for Code Exchange) parameters."""

    code_verifier: str = Field(..., min_length=43, max_length=128)
    code_challenge: str = Field(..., min_length=43, max_length=128)

    @classmethod
    def generate(cls) -> "PKCEParameters":
        """Generate new PKCE parameters."""
        code_verifier = "".join(secrets.choice(string.ascii_letters + string.digits + "-._~") for _ in range(128))
        digest = hashlib.sha256(code_verifier.encode()).digest()
        code_challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        return cls(code_verifier=code_verifier, code_challenge=code_challenge)


class TokenStorage(Protocol):
    """Protocol for token storage implementations."""

    async def get_tokens(self) -> OAuthToken | None:
        """Get stored tokens."""
        ...

    async def set_tokens(self, tokens: OAuthToken) -> None:
        """Store tokens."""
        ...

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        """Get stored client information."""
        ...

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Store client information."""
        ...


@dataclass
class OAuthContext:
    """OAuth flow context."""

    server_url: str
    client_metadata: OAuthClientMetadata
    storage: TokenStorage
    redirect_handler: Callable[[str], Awaitable[None]] | None
    callback_handler: Callable[[], Awaitable[AuthorizationCodeResult]] | None
    client_metadata_url: str | None = None

    # Discovered metadata
    protected_resource_metadata: ProtectedResourceMetadata | None = None
    oauth_metadata: OAuthMetadata | None = None
    auth_server_url: str | None = None
    protocol_version: str | None = None

    # Client registration
    client_info: OAuthClientInformationFull | None = None

    # Token management
    current_tokens: OAuthToken | None = None
    token_expiry_time: float | None = None

    # State
    lock: anyio.Lock = field(default_factory=anyio.Lock)

    def get_authorization_base_url(self, server_url: str) -> str:
        """Extract base URL by removing path component."""
        parsed = urlparse(server_url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def update_token_expiry(self, token: OAuthToken) -> None:
        """Update token expiry time using shared util function."""
        self.token_expiry_time = calculate_token_expiry(token.expires_in)

    def is_token_valid(self) -> bool:
        """Check if current token is valid."""
        return bool(
            self.current_tokens
            and self.current_tokens.access_token
            and (not self.token_expiry_time or time.time() <= self.token_expiry_time)
        )

    def can_refresh_token(self) -> bool:
        """Check if token can be refreshed."""
        return bool(self.current_tokens and self.current_tokens.refresh_token and self.client_info)

    def clear_tokens(self) -> None:
        """Clear current tokens."""
        self.current_tokens = None
        self.token_expiry_time = None

    def get_resource_url(self) -> str:
        """Get resource URL for RFC 8707.

        Uses PRM resource if it's a valid parent, otherwise uses canonical server URL.
        """
        resource = resource_url_from_server_url(self.server_url)

        # If PRM provides a resource that's a valid parent, use it
        if self.protected_resource_metadata and self.protected_resource_metadata.resource:
            prm_resource = str(self.protected_resource_metadata.resource)
            if check_resource_allowed(requested_resource=resource, configured_resource=prm_resource):
                resource = prm_resource

        return resource

    def should_include_resource_param(self, protocol_version: str | None = None) -> bool:
        """Determine if the resource parameter should be included in OAuth requests.

        Returns True if:
        - Protected resource metadata is available, OR
        - MCP-Protocol-Version header is 2025-06-18 or later
        """
        # If we have protected resource metadata, include the resource param
        if self.protected_resource_metadata is not None:
            return True

        # If no protocol version provided, don't include resource param
        if not protocol_version:
            return False

        return is_version_at_least(protocol_version, "2025-06-18")

    def prepare_token_auth(
        self, data: dict[str, str], headers: dict[str, str] | None = None
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Prepare authentication for token requests.

        Args:
            data: The form data to send
            headers: Optional headers dict to update

        Returns:
            Tuple of (updated_data, updated_headers)

        Raises:
            OAuthTokenError: The client record carries a `token_endpoint_auth_method` this
                client does not know. A dynamic registration assigning an unusable method is
                rejected earlier, by `check_registration_usable`; this fires for a stored or
                pre-registered record that reaches a token request with such a method.
        """
        if headers is None:
            headers = {}  # pragma: no cover

        if not self.client_info:
            return data, headers

        auth_method = self.client_info.token_endpoint_auth_method

        if auth_method == "client_secret_basic" and self.client_info.client_secret:
            # URL-encode client ID and secret per RFC 6749 Section 2.3.1
            encoded_id = quote(self.client_info.client_id, safe="")
            encoded_secret = quote(self.client_info.client_secret, safe="")
            credentials = f"{encoded_id}:{encoded_secret}"
            encoded_credentials = base64.b64encode(credentials.encode()).decode()
            headers["Authorization"] = f"Basic {encoded_credentials}"
            # Don't include client_secret in body for basic auth
            data = {k: v for k, v in data.items() if k != "client_secret"}
        elif auth_method == "client_secret_post" and self.client_info.client_secret:
            # Include client_id and client_secret in request body (RFC 6749 §2.3.1)
            data["client_id"] = self.client_info.client_id
            data["client_secret"] = self.client_info.client_secret
        elif auth_method not in _KNOWN_TOKEN_ENDPOINT_AUTH_METHODS:
            raise OAuthTokenError(f"Registered client uses unsupported token_endpoint_auth_method {auth_method!r}")
        # For "none" (or absent), don't add any client_secret; "private_key_jwt" adds its
        # assertion in the provider that implements it, not here.

        return data, headers


_ORIGIN_URL = TypeAdapter(AnyHttpUrl, config=ConfigDict(url_preserve_empty_path=True))


def _origin_issuer(server_url: str) -> str:
    """The resource server's origin as an issuer identifier: `scheme://authority`, rendered the way
    `OAuthMetadata.issuer` renders URLs (host case, default ports) so the two compare as strings."""
    parsed = urlparse(server_url)
    return str(_ORIGIN_URL.validate_python(f"{parsed.scheme}://{parsed.netloc}"))



class OAuthFlow:
    """Orchestrates the OAuth2 flow logic and state machine.

    This class is decoupled from the httpx2.Auth implementation to allow reuse
    in proxy and gateway services.
    """

    def __init__(
        self,
        context: OAuthContext,
        validate_resource_url: Callable[[str, str | None], Awaitable[None]] | None = None,
    ):
        self.context = context
        self._validate_resource_url_callback = validate_resource_url

    async def initialize(self) -> None:
        """Load stored tokens and client info."""
        self.context.current_tokens = await self.context.storage.get_tokens()
        self.context.client_info = await self.context.storage.get_client_info()

    def get_resource_prm_discovery_urls(self, response: httpx2.Response) -> list[str]:
        """Get URLs to try for protected resource metadata discovery."""
        www_auth_resource_metadata_url = extract_resource_metadata_from_www_auth(response)
        return build_protected_resource_metadata_discovery_urls(
            www_auth_resource_metadata_url, self.context.server_url
        )

    async def handle_prm_response(self, response: httpx2.Response) -> bool:
        """Handle PRM discovery response. Returns True if metadata was discovered.
        
        Does not raise on 5xx/429, allowing the caller to decide whether to try the next URL.
        """
        prm = await handle_protected_resource_response(response)
        if prm:
            # Validate PRM resource matches server URL (RFC 8707)
            await self.validate_resource_match(prm)
            self.context.protected_resource_metadata = prm

            if prm.authorization_servers:
                self.context.auth_server_url = str(prm.authorization_servers[0])
            return True
        return False

    def get_expected_issuer(self) -> str:
        """The issuer that authorization server metadata and client credentials must belong to."""
        return self.context.auth_server_url or _origin_issuer(self.context.server_url)

    def evaluate_issuer_change(self, expected_issuer: str) -> bool:
        """Check if the issuer has changed and discard bound credentials if so.
        
        Returns True if credentials were discarded.
        """
        if self.context.client_info is not None and not credentials_match_issuer(
            self.context.client_info, expected_issuer, self.context.client_metadata_url
        ):
            logger.debug("Authorization server changed; discarding bound credentials and re-registering")
            self.context.client_info = None
            self.context.clear_tokens()
            self.context.oauth_metadata = None
            return True
        return False

    def get_oasm_discovery_urls(self) -> list[str]:
        """Get URLs to try for OAuth authorization server metadata discovery."""
        return build_oauth_authorization_server_metadata_discovery_urls(
            self.context.auth_server_url, self.context.server_url
        )

    async def handle_oasm_response(self, response: httpx2.Response, expected_issuer: str | None = None) -> tuple[bool, str | None]:
        """Handle OASM discovery response. 
        
        If expected_issuer is provided, validates the metadata issuer.
        
        Returns:
            Tuple of (Success, Effective Issuer)
        """
        ok, asm = await handle_auth_metadata_response(response)
        if not ok:
            return False, expected_issuer

        if ok and asm:
            if expected_issuer is not None:
                # SEP-2468 / RFC 8414 §3.3: the metadata must name the expected issuer.
                if self.context.auth_server_url is None and issuers_match(str(asm.issuer), expected_issuer):
                    expected_issuer = str(asm.issuer)
                validate_metadata_issuer(asm, expected_issuer)
            
            self.context.oauth_metadata = asm
            return True, expected_issuer
        
        return False, expected_issuer

    def select_scopes(self, response: httpx2.Response, step_up: bool, granted_scope: str | None) -> None:
        """Apply scope selection strategy."""
        challenged_scope = get_client_metadata_scopes(
            extract_scope_from_www_auth(response),
            self.context.protected_resource_metadata,
            self.context.oauth_metadata,
            self.context.client_metadata.grant_types,
        )
        if step_up:
            # SEP-2350: union previously requested scopes with the newly challenged ones
            prior_scope = union_scopes(self.context.client_metadata.scope, granted_scope)
            self.context.client_metadata.scope = union_scopes(prior_scope, challenged_scope)
        else:
            self.context.client_metadata.scope = challenged_scope

    async def prepare_client(self) -> httpx2.Request | None:
        """Check if client needs registration. Returns a registration request if needed."""
        if self.context.client_info:
            return None

        # Determine if we should use CIMD or DCR
        if should_use_client_metadata_url(self.context.oauth_metadata, self.context.client_metadata_url):
            logger.debug(f"Using URL-based client ID (CIMD): {self.context.client_metadata_url}")
            client_information = create_client_info_from_metadata_url(
                self.context.client_metadata_url,  # type: ignore[arg-type]
                redirect_uris=self.context.client_metadata.redirect_uris,
            )
            client_information.issuer = self.get_expected_issuer() if self.context.oauth_metadata is not None else None
            self.context.client_info = client_information
            await self.context.storage.set_client_info(client_information)
            return None
        
        # Needs Dynamic Client Registration
        fallback_base = self.context.get_authorization_base_url(self.context.server_url)
        return create_client_registration_request(
            self.context.oauth_metadata, self.context.client_metadata, fallback_base
        )

    async def handle_registration_response(self, response: httpx2.Response) -> None:
        """Handle client registration response."""
        client_information = await handle_registration_response(response)
        check_registration_usable(client_information)

        # Record issuer binding
        discovered_issuer = self.get_expected_issuer() if self.context.oauth_metadata is not None else None
        fallback_base = self.context.get_authorization_base_url(self.context.server_url)
        
        if (
            self.context.oauth_metadata is not None
            and discovered_issuer is not None
            and (
                self.context.oauth_metadata.registration_endpoint is not None
                or self.context.get_authorization_base_url(discovered_issuer) == fallback_base
            )
        ):
            client_information.issuer = discovered_issuer
        
        self.context.client_info = client_information
        await self.context.storage.set_client_info(client_information)

    async def get_authorization_url(self) -> tuple[str, PKCEParameters, str]:
        """Generate authorization URL and PKCE parameters."""
        if self.context.client_metadata.redirect_uris is None:
            raise OAuthFlowError("No redirect URIs provided for authorization code grant")

        if self.context.oauth_metadata and self.context.oauth_metadata.authorization_endpoint:
            auth_endpoint = str(self.context.oauth_metadata.authorization_endpoint)
        else:
            auth_base_url = self.context.get_authorization_base_url(self.context.server_url)
            auth_endpoint = urljoin(auth_base_url, "/authorize")

        if not self.context.client_info:
            raise OAuthFlowError("No client info available for authorization")

        # Generate PKCE parameters
        pkce_params = PKCEParameters.generate()
        state = secrets.token_urlsafe(32)

        auth_params = {
            "response_type": "code",
            "client_id": self.context.client_info.client_id,
            "redirect_uri": str(self.context.client_metadata.redirect_uris[0]),
            "state": state,
            "code_challenge": pkce_params.code_challenge,
            "code_challenge_method": "S256",
        }

        # Only include resource param if conditions are met
        if self.context.should_include_resource_param(self.context.protocol_version):
            auth_params["resource"] = self.context.get_resource_url()

        if self.context.client_metadata.scope:
            auth_params["scope"] = self.context.client_metadata.scope
            if "offline_access" in self.context.client_metadata.scope.split():
                auth_params["prompt"] = "consent"

        authorization_url = f"{auth_endpoint}?{urlencode(auth_params)}"
        return authorization_url, pkce_params, state

    async def get_token_request_for_code(self, auth_code: str, code_verifier: str) -> httpx2.Request:
        """Build token exchange request for authorization_code flow."""
        if self.context.client_metadata.redirect_uris is None:
            raise OAuthFlowError("No redirect URIs provided for authorization code grant")
        if not self.context.client_info:
            raise OAuthFlowError("Missing client info")

        token_url = self.get_token_endpoint()
        token_data: dict[str, Any] = {
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": str(self.context.client_metadata.redirect_uris[0]),
            "client_id": self.context.client_info.client_id,
            "code_verifier": code_verifier,
        }

        if self.context.should_include_resource_param(self.context.protocol_version):
            token_data["resource"] = self.context.get_resource_url()

        # Prepare authentication
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        token_data, headers = self.context.prepare_token_auth(token_data, headers)

        return httpx2.Request("POST", token_url, data=token_data, headers=headers)

    def get_token_endpoint(self) -> str:
        """Get the token endpoint URL."""
        if self.context.oauth_metadata and self.context.oauth_metadata.token_endpoint:
            return str(self.context.oauth_metadata.token_endpoint)
        auth_base_url = self.context.get_authorization_base_url(self.context.server_url)
        return urljoin(auth_base_url, "/token")

    async def handle_token_response(self, response: httpx2.Response) -> None:
        """Handle token exchange response."""
        if response.status_code not in {200, 201}:
            body = await response.aread()
            body_text = body.decode("utf-8")
            raise OAuthTokenError(
                f"Token exchange failed ({response.status_code}){redirect_note(response)}: {body_text}"
            )

        token_response = await handle_token_response_scopes(response)
        if token_response.scope is None:
            token_response.scope = self.context.client_metadata.scope

        self.context.current_tokens = token_response
        self.context.update_token_expiry(token_response)
        await self.context.storage.set_tokens(token_response)

    async def get_refresh_request(self) -> httpx2.Request:
        """Build token refresh request."""
        if not self.context.current_tokens or not self.context.current_tokens.refresh_token:
            raise OAuthTokenError("No refresh token available")

        if not self.context.client_info or not self.context.client_info.client_id:
            raise OAuthTokenError("No client info available")

        token_url = self.get_token_endpoint()
        refresh_data: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": self.context.current_tokens.refresh_token,
            "client_id": self.context.client_info.client_id,
        }

        if self.context.should_include_resource_param(self.context.protocol_version):
            refresh_data["resource"] = self.context.get_resource_url()

        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        refresh_data, headers = self.context.prepare_token_auth(refresh_data, headers)

        return httpx2.Request("POST", token_url, data=refresh_data, headers=headers)

    async def handle_refresh_response(self, response: httpx2.Response) -> bool:
        """Handle token refresh response. Returns True if successful."""
        if response.status_code != 200:
            logger.warning(f"Token refresh failed: {response.status_code}{redirect_note(response)}")
            self.context.clear_tokens()
            return False

        try:
            content = await response.aread()
            token_response = OAuthToken.model_validate_json(content)

            prior = self.context.current_tokens
            if token_response.scope is None and prior is not None:
                token_response.scope = prior.scope
            if token_response.refresh_token is None and prior is not None:
                token_response.refresh_token = prior.refresh_token

            self.context.current_tokens = token_response
            self.context.update_token_expiry(token_response)
            await self.context.storage.set_tokens(token_response)

            return True
        except ValidationError:
            logger.exception("Invalid refresh response")
            self.context.clear_tokens()
            return False

    async def validate_resource_match(self, prm: ProtectedResourceMetadata) -> None:
        """Validate that PRM resource matches the server URL per RFC 8707."""
        prm_resource = str(prm.resource) if prm.resource else None

        if self._validate_resource_url_callback is not None:
            await self._validate_resource_url_callback(self.context.server_url, prm_resource)
            return

        if not prm_resource:
            return
        default_resource = resource_url_from_server_url(self.context.server_url)
        if not check_resource_allowed(requested_resource=default_resource, configured_resource=prm_resource):
            raise OAuthFlowError(f"Protected resource {prm_resource} does not match expected {default_resource}")

class OAuthClientProvider(RedirectAwareAuth):
    """OAuth2 authentication for httpx2.

    Handles OAuth flow with automatic client registration and token storage.
    Delegates flow logic to OAuthFlow.
    """

    requires_response_body = True

    def __init__(
        self,
        server_url: str,
        client_metadata: OAuthClientMetadata,
        storage: TokenStorage,
        redirect_handler: Callable[[str], Awaitable[None]] | None = None,
        callback_handler: Callable[[], Awaitable[AuthorizationCodeResult]] | None = None,
        client_metadata_url: str | None = None,
        validate_resource_url: Callable[[str, str | None], Awaitable[None]] | None = None,
    ):
        """Initialize OAuth2 authentication.

        Args:
            server_url: The MCP server URL.
            client_metadata: OAuth client metadata for registration.
            storage: Token storage implementation.
            redirect_handler: Handler for authorization redirects.
            callback_handler: Handler for authorization callbacks.
            client_metadata_url: URL-based client ID. When provided and the server
                advertises client_id_metadata_document_supported=True, this URL will be
                used as the client_id instead of performing dynamic client registration.
                Must be a valid HTTPS URL with a non-root pathname.
            validate_resource_url: Optional callback to override resource URL validation.
                Called with (server_url, prm_resource) where prm_resource is the resource
                from Protected Resource Metadata (or None if not present). If not provided,
                default validation rejects mismatched resources per RFC 8707.

        Raises:
            ValueError: If client_metadata_url is provided but not a valid HTTPS URL
                with a non-root pathname.
        """
        # Validate client_metadata_url if provided
        if client_metadata_url is not None and not is_valid_client_metadata_url(client_metadata_url):
            raise ValueError(
                f"client_metadata_url must be a valid HTTPS URL with a non-root pathname, got: {client_metadata_url}"
            )

        self.context = OAuthContext(
            server_url=server_url,
            client_metadata=client_metadata,
            storage=storage,
            redirect_handler=redirect_handler,
            callback_handler=callback_handler,
            client_metadata_url=client_metadata_url,
        )
        self.flow = OAuthFlow(self.context, validate_resource_url=validate_resource_url)
        self._initialized = False

    async def _handle_protected_resource_response(self, response: httpx2.Response) -> bool:
        return await self.flow.handle_prm_response(response)

    async def _perform_authorization(self) -> httpx2.Request:
        """Perform the authorization flow."""
        auth_code, code_verifier = await self._perform_authorization_code_grant()
        token_request = await self.flow.get_token_request_for_code(auth_code, code_verifier)
        return token_request

    async def _perform_authorization_code_grant(self) -> tuple[str, str]:
        auth_url, pkce_params, state = await self.flow.get_authorization_url()
        
        if not self.context.redirect_handler:
            raise OAuthFlowError("No redirect handler provided")
        if not self.context.callback_handler:
            raise OAuthFlowError("No callback handler provided")

        await self.context.redirect_handler(auth_url)
        result = await self.context.callback_handler()

        if result.state is None or not secrets.compare_digest(result.state, state):
            raise OAuthFlowError(f"State parameter mismatch: {result.state} != {state}")

        validate_authorization_response_iss(result.iss, self.context.oauth_metadata)

        if not result.code:
            raise OAuthFlowError("No authorization code received")

        return result.code, pkce_params.code_verifier

    def _get_token_endpoint(self) -> str:
        return self.flow.get_token_endpoint()

    async def _exchange_token_authorization_code(self, auth_code: str, code_verifier: str) -> httpx2.Request:
        return await self.flow.get_token_request_for_code(auth_code, code_verifier)

    async def _handle_token_response(self, response: httpx2.Response) -> None:
        await self.flow.handle_token_response(response)

    async def _refresh_token(self) -> httpx2.Request:
        return await self.flow.get_refresh_request()

    async def _handle_refresh_response(self, response: httpx2.Response) -> bool:
        return await self.flow.handle_refresh_response(response)

    async def _initialize(self) -> None:
        """Load stored tokens and client info."""
        await self.flow.initialize()
        self._initialized = True

    def _add_auth_header(self, request: httpx2.Request) -> None:
        """Add authorization header to request if we have valid tokens."""
        if self.context.current_tokens and self.context.current_tokens.access_token:
            request.headers["Authorization"] = f"Bearer {self.context.current_tokens.access_token}"

    async def _handle_oauth_metadata_response(self, response: httpx2.Response) -> None:
        # Compatibility: original method didn't validate issuer
        content = await response.aread()
        metadata = OAuthMetadata.model_validate_json(content)
        self.context.oauth_metadata = metadata

    async def _validate_resource_match(self, prm: ProtectedResourceMetadata) -> None:
        await self.flow.validate_resource_match(prm)

    def _select_authorization_server(self, advertised: list[str]) -> str:
        return advertised[0]

    def _expected_issuer(self) -> str:
        return self.flow.get_expected_issuer()

    async def _auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        """The OAuth flow proper; `async_auth_flow` drives it (see `RedirectAwareAuth`)."""
        async with self.context.lock:
            if not self._initialized:
                await self._initialize()

            # Capture protocol version from request headers
            self.context.protocol_version = request.headers.get(MCP_PROTOCOL_VERSION_HEADER)

            if not self.context.is_token_valid() and self.context.can_refresh_token():
                # Try to refresh token
                refresh_request = await self.flow.get_refresh_request()
                refresh_response = yield refresh_request

                if not await self.flow.handle_refresh_response(refresh_response):
                    # Refresh failed, need full re-authentication
                    self._initialized = False

            if self.context.is_token_valid():
                self._add_auth_header(request)

            response = yield request

            step_up = (
                response.status_code == 403 and extract_field_from_www_auth(response, "error") == "insufficient_scope"
            )

            if response.status_code == 401 or step_up:
                # Perform full OAuth flow
                try:
                    # Read before discovery, which may clear the tokens
                    granted_scope = self.context.current_tokens.scope if self.context.current_tokens else None

                    if response.status_code == 401 or self.context.oauth_metadata is None:
                        # Step 1: Discover protected resource metadata
                        prm_urls = self.flow.get_resource_prm_discovery_urls(response)
                        prm_request_failed: int | None = None
                        for url in prm_urls:
                            res = yield create_oauth_metadata_request(url)
                            if res.status_code >= 500 or res.status_code == 429:
                                prm_request_failed = res.status_code
                            if await self.flow.handle_prm_response(res):
                                break
                        else:
                            if prm_request_failed is not None:
                                raise OAuthFlowError(f"Protected resource metadata request failed: HTTP {prm_request_failed}")

                        expected_issuer = self.flow.get_expected_issuer()
                        
                        # SEP-2352: Evaluate issuer change BEFORE Step 2
                        self.flow.evaluate_issuer_change(expected_issuer)

                        # Step 2: Discover OAuth Authorization Server Metadata (OASM)
                        asm_urls = self.flow.get_oasm_discovery_urls()
                        for url in asm_urls:
                            res = yield create_oauth_metadata_request(url)
                            ok, expected_issuer = await self.flow.handle_oasm_response(res, expected_issuer)
                            if ok:
                                break

                    # Step 3: Apply scope selection strategy
                    self.flow.select_scopes(response, step_up, granted_scope)

                    # Step 4: Register client
                    reg_request = await self.flow.prepare_client()
                    if reg_request:
                        reg_response = yield reg_request
                        await self.flow.handle_registration_response(reg_response)

                    # Step 5: Perform authorization and complete token exchange
                    token_response = yield await self._perform_authorization()
                    await self._handle_token_response(token_response)

                except Exception:
                    logger.exception("OAuth flow error")
                    raise

                # Retry with new tokens
                self._add_auth_header(request)
                yield request
