"""Google OAuth 2.0 (Authorization Code + PKCE) Authentication & Encrypted Token Management."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from cryptography.fernet import Fernet
from sqlalchemy.orm import Session

from core.config.settings import get_settings
from core.domain.models import ActorContext
from core.exceptions.errors import NotFoundError, ValidationError
from infrastructure.database.models import GoogleOAuthSessionORM
from modules.security.service import AuditService

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"

DEFAULT_GOOGLE_SCOPES = [
    "openid",
    "email",
    "profile",
    "https://www.googleapis.com/auth/drive.file",
]

# In-memory PKCE state store (state -> {code_verifier, tenant_id, actor_id, created_at})
_PKCE_STATE_STORE: dict[str, dict[str, Any]] = {}


class GoogleOAuthService:
    """
    Handles Google OAuth 2.0 + PKCE sign-in so users can bind their own Google Account,
    sync notebooks/artifacts to their Google Drive, and execute pipelines inside their
    own Google Colab instances.
    """

    def __init__(self, secret_key: str | None = None) -> None:
        settings = get_settings()
        raw = (secret_key or settings.secret_key).encode("utf-8")
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
        self._fernet = Fernet(derived)
        self._audit = AuditService()

    def is_oauth_configured(self) -> bool:
        settings = get_settings()
        return bool(settings.google_client_id and settings.google_client_secret)

    def create_authorization_url(self, actor: ActorContext, redirect_uri: str | None = None) -> dict[str, Any]:
        """Generate a Google OAuth 2.0 + PKCE authorization URL and state token."""
        settings = get_settings()
        state = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("utf-8")).digest())
            .rstrip(b"=")
            .decode("utf-8")
        )
        effective_redirect = redirect_uri or settings.google_redirect_uri
        _PKCE_STATE_STORE[state] = {
            "code_verifier": code_verifier,
            "tenant_id": actor.tenant_id,
            "actor_id": actor.actor_id,
            "redirect_uri": effective_redirect,
            "created_at": datetime.now(timezone.utc),
        }

        client_id = settings.google_client_id or "CONFIGURE_GOOGLE_CLIENT_ID"
        params = {
            "client_id": client_id,
            "redirect_uri": effective_redirect,
            "response_type": "code",
            "scope": " ".join(DEFAULT_GOOGLE_SCOPES),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return {
            "oauth_configured": self.is_oauth_configured(),
            "authorization_url": f"{GOOGLE_AUTH_URL}?{urlencode(params)}",
            "state": state,
            "scopes": DEFAULT_GOOGLE_SCOPES,
            "redirect_uri": effective_redirect,
        }

    def exchange_code_and_create_session(
        self,
        db: Session,
        code: str,
        state: str,
    ) -> dict[str, Any]:
        """Exchange Google OAuth authorization code + PKCE verifier for encrypted session tokens."""
        pkce = _PKCE_STATE_STORE.pop(state, None)
        if pkce is None:
            raise ValidationError("Invalid or expired OAuth state parameter")

        settings = get_settings()
        if not self.is_oauth_configured():
            raise ValidationError(
                "Google OAuth credentials (CAPABILITY_OS_GOOGLE_CLIENT_ID / SECRET) are not configured on this server"
            )

        with httpx.Client(timeout=20.0) as client:
            token_resp = client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": settings.google_client_id,
                    "client_secret": settings.google_client_secret,
                    "code": code,
                    "code_verifier": pkce["code_verifier"],
                    "grant_type": "authorization_code",
                    "redirect_uri": pkce["redirect_uri"],
                },
            )
            token_resp.raise_for_status()
            tokens = token_resp.json()

            profile_resp = client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            profile_resp.raise_for_status()
            profile = profile_resp.json()

        actor = ActorContext(tenant_id=pkce["tenant_id"], actor_id=pkce["actor_id"])
        return self._persist_session(
            db=db,
            actor=actor,
            google_sub=profile.get("sub", secrets.token_hex(12)),
            email=profile.get("email", ""),
            name=profile.get("name", ""),
            picture_url=profile.get("picture", ""),
            tokens=tokens,
            auth_mode="oauth2",
        )

    def connect_local_google_account(
        self,
        db: Session,
        actor: ActorContext,
        email: str,
        name: str = "",
        access_token: str | None = None,
    ) -> dict[str, Any]:
        """
        Connect a user's Google account in local/BYO-token mode (when testing locally or using a
        short-lived Google OAuth access token directly without deploying a public OAuth callback).
        """
        if "@" not in email:
            raise ValidationError("Please provide a valid Google email address")
        sub = hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:24]
        tokens = {"access_token": access_token} if access_token else {}
        return self._persist_session(
            db=db,
            actor=actor,
            google_sub=sub,
            email=email.strip().lower(),
            name=name.strip() or email.split("@")[0],
            picture_url="",
            tokens=tokens,
            auth_mode="byo_token" if access_token else "local_dev",
        )

    def _persist_session(
        self,
        db: Session,
        actor: ActorContext,
        google_sub: str,
        email: str,
        name: str,
        picture_url: str,
        tokens: dict[str, Any],
        auth_mode: str,
    ) -> dict[str, Any]:
        # Deactivate prior active sessions for same tenant+email
        prior = (
            db.query(GoogleOAuthSessionORM)
            .filter(
                GoogleOAuthSessionORM.tenant_id == actor.tenant_id,
                GoogleOAuthSessionORM.email == email,
                GoogleOAuthSessionORM.is_active.is_(True),
            )
            .all()
        )
        for p in prior:
            p.is_active = False

        encrypted = self._fernet.encrypt(json.dumps(tokens).encode("utf-8")).decode("utf-8") if tokens else ""
        expires_in = int(tokens.get("expires_in", 3600))
        sess = GoogleOAuthSessionORM(
            tenant_id=actor.tenant_id,
            actor_id=actor.actor_id,
            google_sub=google_sub,
            email=email,
            name=name,
            picture_url=picture_url,
            scopes_json=DEFAULT_GOOGLE_SCOPES,
            encrypted_tokens=encrypted,
            auth_mode=auth_mode,
            is_active=True,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=expires_in),
        )
        db.add(sess)
        db.flush()

        self._audit.record(
            db,
            actor,
            action="auth.google_connected",
            resource_type="google_oauth_session",
            resource_id=sess.id,
            details={"email": email, "auth_mode": auth_mode},
        )
        return self.serialize(sess)

    def get_active_session(self, db: Session, tenant_id: str, session_id: str | None = None) -> GoogleOAuthSessionORM | None:
        q = db.query(GoogleOAuthSessionORM).filter(
            GoogleOAuthSessionORM.tenant_id == tenant_id,
            GoogleOAuthSessionORM.is_active.is_(True),
        )
        if session_id:
            q = q.filter(GoogleOAuthSessionORM.id == session_id)
        return q.order_by(GoogleOAuthSessionORM.created_at.desc()).first()

    def decrypt_tokens(self, sess: GoogleOAuthSessionORM) -> dict[str, Any]:
        if not sess.encrypted_tokens:
            return {}
        raw = self._fernet.decrypt(sess.encrypted_tokens.encode("utf-8")).decode("utf-8")
        return json.loads(raw)

    def logout(self, db: Session, actor: ActorContext, session_id: str | None = None) -> dict[str, Any]:
        sess = self.get_active_session(db, actor.tenant_id, session_id=session_id)
        if sess is None:
            raise NotFoundError("No active Google session found")
        sess.is_active = False
        sess.encrypted_tokens = ""
        db.flush()
        self._audit.record(
            db,
            actor,
            action="auth.google_disconnected",
            resource_type="google_oauth_session",
            resource_id=sess.id,
            details={"email": sess.email},
        )
        return {"disconnected": True, "email": sess.email}

    @staticmethod
    def serialize(sess: GoogleOAuthSessionORM) -> dict[str, Any]:
        return {
            "session_id": sess.id,
            "tenant_id": sess.tenant_id,
            "email": sess.email,
            "name": sess.name,
            "picture_url": sess.picture_url,
            "scopes": sess.scopes_json,
            "drive_folder_id": sess.drive_folder_id,
            "auth_mode": sess.auth_mode,
            "has_drive_token": bool(sess.encrypted_tokens),
            "is_active": sess.is_active,
            "expires_at": sess.expires_at.isoformat() if sess.expires_at else None,
            "created_at": sess.created_at.isoformat() if sess.created_at else None,
        }
