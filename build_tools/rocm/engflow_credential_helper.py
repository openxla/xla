#!/usr/bin/env python3
# Copyright 2026 The OpenXLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Bazel credential helper for the rocm_rbe (EngFlow) RBE backend.

Implements the credential helper protocol
(https://github.com/EngFlow/credential-helper-spec/blob/main/spec.md):
Bazel invokes `<this> get`, feeding `{"uri": "..."}` on stdin, and expects
`{"headers": {...}}` on stdout (or `{}` when the request URI is not an
allowlisted HTTPS EngFlow endpoint). The headers are the ones engflow_auth
(https://github.com/EngFlow/auth) sends.

The token is an EngFlow service API JWT
(https://docs.engflow.com/re/config/service-tokens.html) that the CI runners
mount at /data/actinolite-jwt. ENGFLOW_TOKEN_FILE overrides the path.
"""

import base64
import datetime
import json
import os
import re
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, TextIO
import urllib.parse

DEFAULT_TOKEN_FILE = "/data/actinolite-jwt"
ALLOWED_TARGET_HOSTS = frozenset({
    "actinolite.cluster.engflow.com",
    "internal.actinolite.cluster.engflow.com",
})
MAX_REQUEST_CHARS = 64 * 1024
MAX_TOKEN_CHARS = 64 * 1024

# RFC 6750 token characters.
_TOKEN_RE = re.compile(r"[A-Za-z0-9._~+/-]+=*")


def _is_supported_target_uri(uri: str) -> bool:
  """Returns whether `uri` is an allowlisted HTTPS EngFlow endpoint."""
  try:
    parsed = urllib.parse.urlsplit(uri)
    port = parsed.port
  except ValueError:
    return False
  return (
      parsed.scheme == "https"
      and parsed.username is None
      and parsed.password is None
      and port in (None, 443)
      and parsed.hostname in ALLOWED_TARGET_HOSTS
  )


def _read_request_uri(stdin: TextIO) -> str:
  """Reads the URI from the JSON credential request on stdin.

  Args:
    stdin: Input stream containing the JSON request `{"uri": "..."}`.

  Returns:
    The requested URI string.

  Raises:
    ValueError: If the request is too large or is not a JSON object with a
      string "uri" field.
  """
  raw = stdin.read(MAX_REQUEST_CHARS + 1)
  if len(raw) > MAX_REQUEST_CHARS:
    raise ValueError(f"request exceeds {MAX_REQUEST_CHARS} characters")
  payload = json.loads(raw)
  uri = payload.get("uri") if isinstance(payload, dict) else None
  if not isinstance(uri, str):
    raise ValueError("request is not a JSON object with a string 'uri' field")
  return uri


def _jwt_expiry(token: str) -> Optional[datetime.datetime]:
  """Returns the time in the "exp" claim of `token`, None if there is none.

  The signature is not verified, that is up to the server.

  Args:
    token: Encoded JWT.
  """
  parts = token.split(".")
  if len(parts) != 3:
    return None
  try:
    claims = json.loads(
        base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
    )
    return datetime.datetime.fromtimestamp(claims["exp"], datetime.timezone.utc)
  except (ValueError, KeyError, TypeError, OverflowError, OSError):
    return None


def read_token(path: str, now: Optional[datetime.datetime] = None) -> str:
  """Reads the token from `path`.

  Args:
    path: File that holds the token.
    now: Current time, overridable for testing.

  Returns:
    The token without surrounding whitespace.

  Raises:
    OSError: If the file cannot be read.
    ValueError: If the content is not a token or the token has expired.
      The message never contains the token.
  """
  with open(path, encoding="utf-8") as f:
    token = f.read(MAX_TOKEN_CHARS + 1).strip()
  if len(token) > MAX_TOKEN_CHARS or not _TOKEN_RE.fullmatch(token):
    raise ValueError("the file does not contain a valid token")
  expiry = _jwt_expiry(token)
  if expiry is not None and expiry <= (
      now or datetime.datetime.now(datetime.timezone.utc)
  ):
    raise ValueError(f"the token expired on {expiry:%Y-%m-%d %H:%M:%S} UTC")
  return token


def get_credentials(
    argv: Sequence[str],
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    environ: Mapping[str, str],
) -> int:
  """Handles a Bazel credential helper invocation.

  Args:
    argv: Command-line arguments (expects `argv[1] == "get"`).
    stdin: Input stream providing the JSON request.
    stdout: Output stream receiving the JSON credential response.
    stderr: Error stream for diagnostics.
    environ: Environment used to look up `ENGFLOW_TOKEN_FILE`.

  Returns:
    Process exit code (0 on success, 1 on error).
  """
  if len(argv) != 2 or argv[1] != "get":
    stderr.write("usage: engflow_credential_helper.py get\n")
    return 1

  try:
    uri = _read_request_uri(stdin)
  except ValueError as e:
    stderr.write(f"engflow_credential_helper: invalid request: {e}\n")
    return 1

  response: Dict[str, Any] = {}
  if _is_supported_target_uri(uri):
    path = environ.get("ENGFLOW_TOKEN_FILE") or DEFAULT_TOKEN_FILE
    try:
      token = read_token(path)
    except (OSError, ValueError) as e:
      stderr.write(
          "engflow_credential_helper: cannot use the EngFlow token in"
          f" {path}: {e}\n"
      )
      return 1
    # "expires" is left out so that Bazel falls back to its 30 min cache and
    # long-running servers pick up a rotated token.
    response["headers"] = {
        "x-engflow-auth-method": ["jwt-v0"],
        "x-engflow-auth-token": [token],
    }

  json.dump(response, stdout)
  return 0


if __name__ == "__main__":
  sys.exit(
      get_credentials(sys.argv, sys.stdin, sys.stdout, sys.stderr, os.environ)
  )
