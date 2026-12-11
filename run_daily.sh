#!/usr/bin/env bash
# Täglicher Lauf des KI-Hedgefonds auf Linux / Raspberry Pi (wird per cron gestartet).
# Ausgabe landet in data/logs/JJJJ-MM-TT.log
cd "$(dirname "$(readlink -f "$0")")" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export PYTHONIOENCODING=utf-8

mkdir -p data/logs

# Nie zwei Läufe gleichzeitig (sonst doppelte Orders)
exec 9>data/.run.lock
flock -n 9 || { echo "Lauf läuft bereits – abgebrochen"; exit 0; }

LOG="data/logs/$(date +%F).log"
{
  echo "===== Start $(date '+%F %T') ====="
  timeout 3600 .venv/bin/python -m hedgefund run
  echo "===== Ende $(date '+%F %T'), Exit-Code $? ====="
} >> "$LOG" 2>&1
