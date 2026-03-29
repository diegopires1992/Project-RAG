#!/bin/sh
set -e

DB_PATH="${DB_PATH:-/app/db}"
AUTO_INDEX="${AUTO_INDEX:-true}"

if [ "$AUTO_INDEX" = "true" ]; then
  if [ ! -d "$DB_PATH" ] || [ -z "$(ls -A "$DB_PATH" 2>/dev/null)" ]; then
    echo "[entrypoint] Vector DB not found or empty. Running create_db.py..."
    python create_db.py
  else
    echo "[entrypoint] Existing vector DB found. Skipping indexing."
  fi
fi

exec python main.py