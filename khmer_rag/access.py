"""Identity validation independent of the UI. OIDC tokens are verified by Streamlit."""

import hashlib
import json
import time


def owner_from_claims(claims, allowed_emails=(), *, now=None):
    """Use issuer + immutable subject, never an email address, as the history owner."""
    if not claims.get("is_logged_in"):
        raise PermissionError("Sign in to continue.")
    issuer, subject = claims.get("iss"), claims.get("sub")
    if not all(isinstance(value, str) and value.strip() for value in (issuer, subject)):
        raise PermissionError("The identity provider did not supply an issuer and subject.")
    expires = claims.get("exp")
    if not isinstance(expires, (int, float)) or expires <= (time.time() if now is None else now):
        raise PermissionError("Your sign-in has expired. Please sign in again.")
    if allowed_emails and (
        claims.get("email_verified") is not True
        or str(claims.get("email", "")).lower() not in allowed_emails
    ):
        raise PermissionError("This account does not have access to the assistant.")
    identity = json.dumps([issuer, subject], separators=(",", ":"))
    return "oidc:" + hashlib.sha256(identity.encode()).hexdigest()
