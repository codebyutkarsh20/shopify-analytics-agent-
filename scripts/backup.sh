#!/usr/bin/env bash
# Nightly backup of the shopify-analytics-bot docker volume (Item 6).
#
# Produces a gzipped tarball of /var/lib/docker/volumes/<project>_bot-data
# and drops it into $BACKUP_DIR (default: /home/azureuser/backups/shopify-bot).
# Rotation keeps the last $BACKUP_KEEP files (default: 14).
#
# Install as a root cron:
#
#     sudo crontab -e
#     30 2 * * * /home/azureuser/shopify-analytics-agent/scripts/backup.sh \
#                 >> /var/log/shopify-bot-backup.log 2>&1
#
# A 2:30 AM IST daily run is well outside peak usage. Adjust as needed.
#
# If BACKUP_REMOTE_HOST is set, the archive is also scp'd there after
# creation. The key must already be trusted (configure ssh-agent or a
# ~/.ssh/config entry).

set -euo pipefail

VOLUME_NAME="${VOLUME_NAME:-shopify-analytics-agent_bot-data}"
BACKUP_DIR="${BACKUP_DIR:-/home/azureuser/backups/shopify-bot}"
BACKUP_KEEP="${BACKUP_KEEP:-14}"
BACKUP_REMOTE_HOST="${BACKUP_REMOTE_HOST:-}"   # e.g. "backup-target:/srv/shopify-bot-backups"

mkdir -p "$BACKUP_DIR"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="$BACKUP_DIR/bot-data-$timestamp.tar.gz"

# Use a disposable alpine container to tar the volume mount. Running as
# root inside the container is fine — only the tarball leaves it.
docker run --rm \
    -v "$VOLUME_NAME":/src:ro \
    -v "$BACKUP_DIR":/out \
    alpine:3.19 \
    sh -c "cd /src && tar -czf /out/bot-data-$timestamp.tar.gz ."

size=$(du -h "$out" | awk '{print $1}')
echo "[$(date -Is)] backup ok: $out ($size)"

# Ship off-host if configured.
if [[ -n "$BACKUP_REMOTE_HOST" ]]; then
    scp -q "$out" "$BACKUP_REMOTE_HOST/" \
        && echo "[$(date -Is)] remote copy ok: $BACKUP_REMOTE_HOST" \
        || echo "[$(date -Is)] remote copy FAILED" >&2
fi

# Rotate: keep the most recent $BACKUP_KEEP.
ls -1t "$BACKUP_DIR"/bot-data-*.tar.gz 2>/dev/null \
    | tail -n +"$((BACKUP_KEEP + 1))" \
    | xargs -r rm -f -- \
    && echo "[$(date -Is)] rotation ok: keeping last $BACKUP_KEEP"
