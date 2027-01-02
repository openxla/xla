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
"""Unit tests for engflow_credential_helper."""

import base64
import datetime
import io
import json
import os
import tempfile
import unittest

from build_tools.rocm import engflow_credential_helper as helper

_URI = "https://internal.actinolite.cluster.engflow.com"


def _jwt(claims: object) -> str:
  payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
  return f"aGVhZGVy.{payload.rstrip('=')}.c2lnbmF0dXJl"


def _timestamp(year: int) -> int:
  return int(
      datetime.datetime(year, 1, 2, tzinfo=datetime.timezone.utc).timestamp()
  )


class EngflowCredentialHelperTest(unittest.TestCase):

  def setUp(self) -> None:
    super().setUp()
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.token_file = os.path.join(tmp.name, "token")

  def _write_token(self, content: str) -> None:
    with open(self.token_file, "w", encoding="utf-8") as f:
      f.write(content)

  def _get(self, request: str, command: str = "get") -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    code = helper.get_credentials(
        ["engflow_credential_helper.py", command],
        io.StringIO(request),
        stdout,
        stderr,
        {"ENGFLOW_TOKEN_FILE": self.token_file},
    )
    return code, stdout.getvalue(), stderr.getvalue()

  def test_returns_token_for_engflow_hosts(self) -> None:
    token = _jwt({"exp": _timestamp(2999)})
    self._write_token(token + "\n")
    for uri in (
        _URI,
        "https://actinolite.cluster.engflow.com",
        _URI + ":443/build.bazel.remote.execution.v2.Capabilities",
    ):
      with self.subTest(uri=uri):
        code, stdout, stderr = self._get(json.dumps({"uri": uri}))
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(
            json.loads(stdout),
            {
                "headers": {
                    "x-engflow-auth-method": ["jwt-v0"],
                    "x-engflow-auth-token": [token],
                }
            },
        )

  def test_does_not_send_token_to_other_uris(self) -> None:
    self._write_token(_jwt({"exp": _timestamp(2999)}))
    for uri in (
        "",
        "https://cas.bb-rbe.amd.com",
        "https://wardite.cluster.engflow.com",
        "https://actinolite.cluster.engflow.com.evil.com",
        "http://actinolite.cluster.engflow.com",
        "https://actinolite.cluster.engflow.com:8443",
        "https://user@actinolite.cluster.engflow.com",
        "https://[",
    ):
      with self.subTest(uri=uri):
        self.assertEqual(self._get(json.dumps({"uri": uri})), (0, "{}", ""))

  def test_accepts_token_without_readable_expiry(self) -> None:
    for token in (
        "opaque-token",
        "a.b.c",
        _jwt({}),
        _jwt({"exp": "soon"}),
        _jwt(["exp"]),
    ):
      with self.subTest(token=token):
        self._write_token(token)
        self.assertEqual(self._get(json.dumps({"uri": _URI}))[0], 0)

  def test_reports_expired_token(self) -> None:
    token = _jwt({"exp": _timestamp(2020)})
    self._write_token(token)
    code, stdout, stderr = self._get(json.dumps({"uri": _URI}))
    self.assertEqual((code, stdout), (1, ""))
    self.assertIn("expired on 2020-01-02 00:00:00 UTC", stderr)
    self.assertNotIn(token, stderr)

  def test_reports_missing_token_file(self) -> None:
    code, stdout, stderr = self._get(json.dumps({"uri": _URI}))
    self.assertEqual((code, stdout), (1, ""))
    self.assertIn(self.token_file, stderr)

  def test_rejects_invalid_token_without_printing_it(self) -> None:
    for content in ("", "secret\r\nX-Injected: 1", "secret token", "s" * 70000):
      with self.subTest(content=content[:20]):
        self._write_token(content)
        code, stdout, stderr = self._get(json.dumps({"uri": _URI}))
        self.assertEqual((code, stdout), (1, ""))
        self.assertIn("valid token", stderr)
        self.assertNotIn("secret", stderr)

  def test_rejects_invalid_requests(self) -> None:
    for request in ("", "{not-json", "[]", "{}", '{"uri": 1}', " " * 70000):
      with self.subTest(request=request[:20]):
        code, stdout, stderr = self._get(request)
        self.assertEqual((code, stdout), (1, ""))
        self.assertIn("invalid request", stderr)

  def test_rejects_unknown_command(self) -> None:
    code, stdout, stderr = self._get(json.dumps({"uri": _URI}), "store")
    self.assertEqual((code, stdout), (1, ""))
    self.assertIn("usage:", stderr)


if __name__ == "__main__":
  unittest.main()
