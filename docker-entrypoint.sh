#!/bin/sh
#
# The image's default user is the fixed unprivileged uid/gid 10001. Compose
# starts the backend entrypoint as root only so an existing host bind mount
# for the Chroma directory can be normalised for that uid; it immediately
# drops privileges before exec'ing uvicorn/streamlit. Nothing else in the
# image is writable by the runtime user.
set -eu

APP_UID=10001
APP_GID=10001
TARGET="${CHROMA_PERSIST_DIR:-/app/chroma_db}"

if [ "$(id -u)" = "0" ]; then
    mkdir -p "$TARGET"
    if ! chown "$APP_UID:$APP_GID" "$TARGET"; then
        echo "rail-crag-entrypoint: cannot chown $TARGET" >&2
        exit 1
    fi
    # Only change entries that are not already owned by the runtime user
    # (config/secrets under /app are never touched).
    if [ -n "$(find "$TARGET" -mindepth 1 \( ! -uid "$APP_UID" -o ! -gid "$APP_GID" \) -print -quit 2>/dev/null)" ]; then
        find "$TARGET" -mindepth 1 \( ! -uid "$APP_UID" -o ! -gid "$APP_GID" \) \
            -exec chown -h "$APP_UID:$APP_GID" {} + || {
            echo "rail-crag-entrypoint: cannot chown contents of $TARGET" >&2
            exit 1
        }
    fi
    exec setpriv --reuid="$APP_UID" --regid="$APP_GID" --clear-groups "$@"
fi

mkdir -p "$TARGET" 2>/dev/null || true
if [ ! -w "$TARGET" ]; then
    echo "rail-crag-entrypoint: $TARGET is not writable by uid $(id -u); chown it to $APP_UID:$APP_GID or mount a writable volume" >&2
    exit 1
fi
exec "$@"
