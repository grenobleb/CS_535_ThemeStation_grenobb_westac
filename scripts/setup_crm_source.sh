#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CRM_REPO="https://github.com/thu-ml/CRM.git"
CRM_COMMIT="4964e36a593070a3045eb0f300935a771ff5c172"
CRM_PATCH="$REPO_ROOT/patches/crm-native-sdpa.patch"

if [ ! -d "$REPO_ROOT/CRM/.git" ]; then
    git clone "$CRM_REPO" "$REPO_ROOT/CRM"
fi

git -C "$REPO_ROOT/CRM" fetch origin
git -C "$REPO_ROOT/CRM" checkout "$CRM_COMMIT"

if git -C "$REPO_ROOT/CRM" apply --check "$CRM_PATCH" 2>/dev/null; then
    git -C "$REPO_ROOT/CRM" apply "$CRM_PATCH"
    echo "Applied CRM native-SDPA patch."
elif git -C "$REPO_ROOT/CRM" apply --reverse --check "$CRM_PATCH" 2>/dev/null; then
    echo "CRM native-SDPA patch is already applied."
else
    echo "ERROR: CRM patch does not match the checked-out CRM revision."
    exit 1
fi

mkdir -p "$REPO_ROOT/crm_weights"

echo "CRM source setup complete."
