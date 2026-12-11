#!/usr/bin/env bash
# Einrichtung auf dem Raspberry Pi (Raspberry Pi OS Lite 64-Bit).
#
#   bash deploy/setup_pi.sh          installiert alles (Python-Umgebung, Claude Code, Zeitzone, Swap)
#   bash deploy/setup_pi.sh --cron   richtet zusätzlich den täglichen Lauf Mo–Fr 16:30 ein
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PROJECT="$(pwd)"

if [ "$(uname -m)" != "aarch64" ]; then
  echo "FEHLER: Dieses System ist $(uname -m). Bitte Raspberry Pi OS Lite (64-bit) installieren." >&2
  exit 1
fi

echo ">> Systempakete"
sudo apt-get update -q
sudo apt-get install -y -q python3-venv python3-pip sqlite3 curl

echo ">> Zeitzone Europe/Berlin"
sudo timedatectl set-timezone Europe/Berlin

echo ">> Swap prüfen (1 GB RAM ist knapp)"
if command -v dphys-swapfile >/dev/null 2>&1; then
  if [ "$(awk '/SwapTotal/ {print $2}' /proc/meminfo)" -lt 900000 ]; then
    sudo dphys-swapfile swapoff || true
    sudo sed -i 's/^#\?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=1024/' /etc/dphys-swapfile
    sudo dphys-swapfile setup && sudo dphys-swapfile swapon
  fi
fi
free -h | sed -n '1,3p'

echo ">> Python-Umgebung (dauert auf dem Pi 3 einige Minuten)"
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

echo ">> Claude Code"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v claude >/dev/null 2>&1; then
  curl -fsSL https://claude.ai/install.sh | bash
fi
claude --version

chmod +x run_daily.sh
mkdir -p data/logs

if [ "${1:-}" = "--cron" ]; then
  echo ">> Täglicher Lauf Mo–Fr 16:30 (cron)"
  ( crontab -l 2>/dev/null | grep -v "run_daily.sh" || true
    echo "30 16 * * 1-5 $PROJECT/run_daily.sh" ) | crontab -
  crontab -l
fi

echo
echo "Fertig. Nächste Schritte:"
echo "  1) claude setup-token            -> Token in .env als CLAUDE_CODE_OAUTH_TOKEN=... eintragen"
echo "  2) .venv/bin/python -m hedgefund check"
echo "  3) bash deploy/setup_pi.sh --cron   (falls noch nicht geschehen)"
