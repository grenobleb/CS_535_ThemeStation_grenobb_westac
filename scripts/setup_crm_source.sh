#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CRM_REPO="https://github.com/thu-ml/CRM.git"
CRM_COMMIT="4964e36a593070a3045eb0f300935a771ff5c172"

if [ ! -d "$REPO_ROOT/CRM/.git" ]; then
    git clone "$CRM_REPO" "$REPO_ROOT/CRM"
fi

git -C "$REPO_ROOT/CRM" fetch origin
git -C "$REPO_ROOT/CRM" checkout "$CRM_COMMIT"

mkdir -p "$REPO_ROOT/crm_weights"

echo "CRM source setup complete."
