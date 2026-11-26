#!/usr/bin/env bash
# Copyright 2025 The OpenXLA Authors.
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
#
# Bazel credential helper for the rocm_rbe_internal RBE backend.
#
# Implements the Bazel/EngFlow credential helper protocol
# (https://github.com/EngFlow/credential-helper-spec/blob/main/spec.md):
# Bazel invokes `<this> get`, feeding `{"uri": "..."}` on stdin, and expects
# `{"headers": {"Authorization": ["Bearer <token>"]}}` on stdout.
#
# Instead of the mTLS client certs used by rocm_rbe_dev, this backend
# authenticates to the Buildbarn cluster at bb-rbe.amd.com with a short-lived
# JWS bearer token minted by an internal token service. That service does not
# require any authentication of its own (it's only reachable on the AMD
# internal network), so this helper fetches a fresh token on every request.
#
# NOTE: the token endpoint URL and response schema below are placeholders --
# token.bb-rbe.amd.com's real API contract wasn't available when this was
# written. The endpoint is overridable via BB_RBE_TOKEN_URL so this can be
# adjusted without code changes once the real service is live.

set -euo pipefail

if [[ "${1:-}" != "get" ]]; then
  echo "usage: bb_rbe_credential_helper.sh get" >&2
  exit 1
fi

# Drain the {"uri": ...} request payload; unused since this helper is only
# ever registered for the *.bb-rbe.amd.com scope in the bazelrc, and the
# same token authorizes cas/exec/bes on that cluster.
cat >/dev/null

token_url="${BB_RBE_TOKEN_URL:-https://token.bb-rbe.amd.com/v1/token}"

response=$(curl -fsS "$token_url")
token=$(printf '%s' "$response" \
  | grep -o '"token"[[:space:]]*:[[:space:]]*"[^"]*"' \
  | sed -E 's/.*:[[:space:]]*"([^"]*)"/\1/')

if [[ -z "$token" ]]; then
  echo "bb_rbe_credential_helper: no token in response from $token_url" >&2
  exit 1
fi

printf '{"headers":{"Authorization":["Bearer %s"]}}' "$token"
