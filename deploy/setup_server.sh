#!/usr/bin/env bash
# Einrichtung auf einem Linux-Server (z. B. Google Cloud e2-micro mit Debian 12, x86_64 oder arm64).
#
#   bash deploy/setup_server.sh          installiert alles (Python-Umgebung, Claude Code, Zeitzone, Swap)
#   bash deploy/setup_server.sh --cron   richtet zusätzlich den täglichen Lauf Mo–Fr 16:30 (Berlin) ein
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
PROJECT="$(pwd)"

echo ">> System: $(uname -m), $(. /etc/os-release && echo "$PRETTY_NAME")"

echo ">> Systempakete"
sudo apt-get update -q
sudo apt-get install -y -q python3-venv python3-pip sqlite3 curl cron

echo ">> Zeitzone Europe/Berlin (der Zeitplan 16:30 gilt deutsche Zeit)"
sudo timedatectl set-timezone Europe/Berlin
sudo systemctl restart cron || true

echo ">> Swap (1 GB RAM ist knapp)"
if [ "$(awk '/SwapTotal/ {print $2}' /proc/meminfo)" -lt 900000 ]; then
  if [ ! -f /swapfile ]; then
    sudo fallocate -l 2G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
  fi
  sudo swapon /swapfile || true
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi
free -h | sed -n '1,3p'

echo ">> Python-Umgebung"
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
  echo ">> Täglicher Lauf Mo–Fr 16:30 Berlin (cron)"
  ( crontab -l 2>/dev/null | grep -v -e "run_daily.sh" -e "^CRON_TZ=" || true
    echo "CRON_TZ=Europe/Berlin"
    echo "30 16 * * 1-5 $PROJECT/run_daily.sh" ) | crontab -
  crontab -l
fi

echo
echo "Fertig. Nächste Schritte:"
echo "  1) claude setup-token            -> Token in .env als CLAUDE_CODE_OAUTH_TOKEN=... eintragen"
echo "  2) .venv/bin/python -m hedgefund check"
echo "  3) bash deploy/setup_server.sh --cron"
