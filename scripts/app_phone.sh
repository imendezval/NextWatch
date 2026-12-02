#!/usr/bin/env bash
# Run the app reachable from your phone over Tailscale only.
# Binds to this machine's Tailscale IPv4 (100.64.0.0/10). Never falls back to
# 0.0.0.0 or any other interface: if Tailscale is not up, it stops.
set -euo pipefail

if ! command -v tailscale >/dev/null 2>&1; then
  echo "app-phone: 'tailscale' not found. Install Tailscale, or use 'pixi run app' (laptop only)." >&2
  exit 1
fi

if ! ip="$(tailscale ip -4 2>/dev/null | head -n 1)" || [ -z "$ip" ]; then
  echo "app-phone: no Tailscale IPv4. Is Tailscale running? Try 'tailscale up'." >&2
  exit 1
fi

# Only accept an address in Tailscale's CGNAT range 100.64.0.0/10.
if ! [[ "$ip" =~ ^100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}$ ]]; then
  echo "app-phone: '$ip' is not a Tailscale address (100.64.0.0/10). Refusing to start." >&2
  exit 1
fi

echo "app-phone: open http://$ip:8000 on your phone (Tailscale must be on there too)."
exec uvicorn --factory apps.api.main:create_app --host "$ip" --port 8000
