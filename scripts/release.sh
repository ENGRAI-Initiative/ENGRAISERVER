#!/bin/sh
# The ENGRAI version lives here and nowhere else. To release:
#   1. Change VERSION below.
#   2. Run ./scripts/release.sh to copy it into every file that needs it.
#   3. Commit and push to master. GitHub builds, tests, tags, and publishes it.
# Pushing without changing VERSION builds and tests, but releases nothing.
VERSION=1.2.1

set -eu
cd "$(dirname "$0")/.."
python3 scripts/check-version.py --write
# The running app reports its installed metadata, so refresh that too.
if [ -d .venv ] && command -v uv >/dev/null 2>&1; then
    uv pip install --quiet --python .venv --no-deps --editable .
fi
printf 'Version is %s everywhere. Commit and push to master when ready.\n' "$VERSION"
