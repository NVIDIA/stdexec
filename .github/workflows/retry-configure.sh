#!/usr/bin/env bash
# Runs a CMake configure command, retrying it when it fails because of a
# transient network problem (a 5xx or 429 from github.com, a truncated or empty
# download, a dropped connection, ...) while fetching dependencies. Any other
# failure is returned right away, so real configure errors are never retried.
#
# usage: retry-configure.sh <build-dir> <command> [args...]
#
# The build directory is deleted between attempts: a half-populated
# _deps/*-subbuild directory can make the retry fail in confusing ways.

set -uo pipefail

build_dir=$1
shift

attempts=${CONFIGURE_ATTEMPTS:-4}

transient='returned error: (429|5[0-9]{2})'
transient+='|hash mismatch \[got=d41d8cd98f00b204e9800998ecf8427e' # md5 of an empty file
transient+="|Could not resolve host|Couldn't connect|Failed to connect"
transient+='|Connection (timed out|reset)|Operation timed out|Timeout was reached'
transient+='|SSL_(ERROR|read)|SSL connect error|Empty reply from server'
transient+='|Recv failure|Send failure|early EOF|RPC failed|unexpected disconnect'

log=$(mktemp)
trap 'rm -f "${log}"' EXIT

for ((attempt = 1; attempt <= attempts; ++attempt)); do
  "$@" 2>&1 | tee "${log}"
  status=${PIPESTATUS[0]}
  if ((status == 0)); then
    exit 0
  fi
  if ((attempt == attempts)) || ! grep -qE "${transient}" "${log}"; then
    exit "${status}"
  fi
  delay=$((15 * attempt))
  echo "::warning::configure failed on a transient network error (attempt ${attempt}/${attempts}); retrying in ${delay}s"
  rm -rf "${build_dir}"
  sleep "${delay}"
done
