# factor-fund-ai-research

**Faktorfonds mit KI-Research (Paper-Trading)**

Ein **regelbasierter Aktienfonds mit KI-Research**, der vollautomatisch über ein **Alpaca-Paper-Konto**
handelt, also mit Spielgeld statt echtem Geld.

> **Kein Anlageprodukt und keine Anlageberatung.** Dies ist ein privates Lern- und Forschungsprojekt.
> Es läuft ausschließlich auf einem Paper-Konto. Ob die Regeln den Markt schlagen, ist **nicht belegt**
> (siehe [Woher die Regeln kommen](#woher-die-regeln-kommen)).

## Worum es geht

Die Frage hinter dem Projekt: *Wie würde ein kleiner „Hedgefonds“ aussehen, in dem KI-Agenten mitarbeiten,
und wie verhindert man, dass die KI dabei Unsinn macht?*

Die Antwort dieses Projekts ist eine klare Arbeitsteilung:

| Wer | Entscheidet über | Warum |
|---|---|---|
| **Feste Regeln** (Python) | welche Aktien, wie viel, wann umgeschichtet wird | nachprüfbar, testbar, kein Bauchgefühl |
| **KI-Research-Agent** (Claude) | nur ein Veto gegen einzelne Käufe | Sprachmodelle sind gut im Lesen von Nachrichten, aber schlecht im Vorhersagen von Kursen |
| **Code-Sicherheitsnetze** | Kreditverbot, Positionsdeckel, Paper-/Live-Sperre | die KI kann sie nicht umgehen |

Die KI darf einen Kauf nur blockieren, wenn sie ein hartes Warnsignal **wörtlich aus den Nachrichten belegt**:
laufende Übernahme, Insolvenzgefahr, Betrugs- oder Bilanzermittlung oder Delisting. Ein erfundener Grund
wird im Code erkannt und ignoriert. Dann rückt nach den Regeln die nächstbeste Aktie nach.

**Was das Projekt zeigt:**
- point-in-time-Fundamentaldaten direkt von der SEC (kein Blick in die Zukunft)
- Faktor-Scoring mit Sektor-Deckel und Halte-Puffer
- Trendfolge als Crash-Schutz
- KI-Agent mit strukturierter Ausgabe und Schutz gegen Prompt-Injection aus News-Texten
- vollautomatischer Betrieb (Windows-Aufgabe, Raspberry Pi oder Linux-Server)
- jede Order, jedes Ziel und jedes Memo im SQLite-Journal
- 45 Tests

## Aufbau

```
                         100 % Paper-Depot
       ┌──────────────────────┼──────────────────────┐
  Kern 70 %             Trend-Schicht 20 %       Themen-Satellit 10 %
  H2: Value + Qualität  URTH (MSCI World), wenn   KI-Infrastruktur, Strom,
  + Momentum, 40 Aktien er über seinem 10-Monats- Robotik, Rüstung: max. 4 Aktien,
  aus dem S&P 500,      Schnitt liegt, sonst      nur wenn sie durch das H2-Tor
  max. 25 % je Sektor   SGOV (kurze US-Anleihen)  kommen (Score obere Hälfte)
       │                      │                      │
       └──── Research-Agent (Claude): Memo zu jedem neuen Kauf, Veto nur bei
             Übernahme / Insolvenz / Betrug / Delisting MIT wörtlichem Beleg aus den News
                              │
             Orders (Alpaca Paper) + Journal (SQLite) -> Report vs. URTH, SPY, QUAL
```

**Rhythmus:** Erstaufbau beim ersten Lauf, danach Umbau halbjährlich (erster Lauf ab 1. April und ab 1. Oktober, wie Backtest-Variante V3).
Die Trend-Regel wird am ersten Lauf jedes Monats geprüft. An allen anderen Tagen wird nur der Depotstand
notiert; freies Cash über 3 % (z. B. nach einer Übernahme) wandert in die Trend-Schicht.

## Woher die Regeln kommen

Der Kern ist die Strategie H2 aus meinem separaten Backtest-Projekt `point-in-time-fcf-backtest` (Regeln vorab registriert).
Dort lag H2 2012–2026 vor Steuern gleichauf mit dem S&P 500 und **wurde nach den eigenen Kriterien
verworfen** (kein Faktor-Alpha, nach Steuern schlechter als der ETF QUAL). Dieser Fonds beobachtet die
Regeln vorwärts im Paper-Konto; ein Vorsprung gegenüber dem MSCI World ist nicht belegt und auch nicht
das Ziel. Themenlisten sind auf den 11.12.2026 festgeschrieben (siehe `config.yaml`).

## Einrichtung (einmalig)

1. **Alpaca-Paper-Konto**: https://app.alpaca.markets → *Paper Trading* → *API Keys*.
2. `.env.example` nach `.env` kopieren, Alpaca-Keys und `SEC_USER_AGENT` (Name + Kontakt, SEC-Pflicht) eintragen.
3. **Claude**: Claude Code mit deinem Abo (`claude auth login`), auf dem Pi `claude setup-token`.
4. Optional: SEC-Daten aus dem Backtest übernehmen (spart den ersten Download):
   `.\.venv\Scripts\python.exe -m hedgefund seed-sec "..\point-in-time-fcf-backtest"`
5. Verbindung testen: `.\.venv\Scripts\python.exe -m hedgefund check`

## Benutzung

```powershell
.\.venv\Scripts\python.exe -m hedgefund run --dry-run --no-research   # durchrechnen, keine Orders, keine KI
.\.venv\Scripts\python.exe -m hedgefund run                           # echter Lauf aufs Paper-Konto
.\.venv\Scripts\python.exe -m hedgefund status                        # Depot, Fonds-Stand, letzte Memos
.\.venv\Scripts\python.exe -m hedgefund report                        # Rendite vs. URTH/SPY/QUAL
.\.venv\Scripts\python.exe -m pytest -q                               # Tests
```

Windows-Aufgabe **„KI-Hedgefonds Tageslauf“**: Mo–Fr **16:30** (= 10:30 New York, Börse offen), startet
`run_daily.ps1`, Logs in `data\logs\`. Läuft nur, wenn der PC an ist; verpasste Läufe werden nachgeholt.
Ist die Börse zu (Feiertag, nachgeholter Lauf am Abend), sendet der Lauf keine Orders.

## Betrieb auf einem Server (läuft ohne deinen PC)

Geht auf einem Linux-Server (z. B. Google Cloud e2-micro mit Debian 12, gratis) oder auf einem
Raspberry Pi 3+ mit Raspberry Pi OS Lite (64-bit). 1 GB RAM reicht.

```bash
git clone https://github.com/Harrleyyy/factor-fund-ai-research.git && cd factor-fund-ai-research
cp .env.example .env && nano .env      # Alpaca-Keys und SEC_USER_AGENT eintragen
bash deploy/setup_server.sh            # Python, Claude Code, Zeitzone, Swap (Pi: deploy/setup_pi.sh)
claude setup-token                     # Token in .env als CLAUDE_CODE_OAUTH_TOKEN=... eintragen
.venv/bin/python -m hedgefund check
bash deploy/setup_server.sh --cron     # täglicher Lauf Mo–Fr 16:30 deutscher Zeit
```

Danach die Windows-Aufgabe deaktivieren, sonst laufen zwei Fonds auf demselben Konto.

## Wichtige Dateien

| Datei | Inhalt |
|---|---|
| `config.yaml` | Gewichte, Regeln, Themenlisten, Research-Agent |
| `hedgefund/fund/h2.py` | Kern-Regeln (aus dem Backtest übernommen) |
| `hedgefund/fund/portfolio.py` | Trend-Regel, Themen-Auswahl, Zielgewichte, Orders |
| `hedgefund/fund/research.py` | Research-Agent und Veto-Regel |
| `hedgefund/fund/runner.py` | Was an welchem Tag passiert |
| `data/journal.sqlite` | Ziele, Orders, Memos, Depotstand (Tabellen `fund_targets`, `research`, `orders`, `equity`) |

Das alte News-Experiment (KI entscheidet täglich) steckt noch im Code: `strategy: news` in `config.yaml`.
Nicht gleichzeitig mit dem Fonds im selben Konto laufen lassen.

## Sicherheitsnetze

- Standard ist **Paper**. Echtgeld nur, wenn `config.yaml: mode: live` **und** `.env: LIVE_TRADING_CONFIRMED=yes`.
- Kein Kredit: Käufe werden auf das vorhandene Cash gekürzt; keine Leerverkäufe, keine Hebel.
- Einzelaktie max. 6 %, Sektorgruppe max. 25 % des Kerns.
- Die KI kann nichts kaufen, nur blockieren, und nur mit wörtlichem Beleg aus den Nachrichten.
- KI-Limit pro Tag (`llm.max_daily_calls`); ist es erreicht, läuft der Fonds ohne Memos weiter.
- News-Texte gelten als nicht vertrauenswürdige Daten (Schutz gegen präparierte Artikel).
