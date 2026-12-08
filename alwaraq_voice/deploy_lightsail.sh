#!/usr/bin/env bash
# Enable Alwaraq Voice on the Lightsail server. Run it from the book-api folder
# AFTER `git pull` (the pulled code already runs fine without voice: the voice
# routes are simply skipped until pipecat-ai is installed):
#
#     cd ~/ev-ai/book-api && git pull && bash alwaraq_voice/deploy_lightsail.sh
#
# It checks the server first and changes nothing if a check fails. Then it backs
# up the installed packages, installs the two voice packages into the Python
# that runs aibook, restarts aibook and checks /alwaraq-voice/health.
#
# Options (environment variables):
#   PYTHON=/path/to/python   the Python that runs aibook (default: python3)
#   PM2_NAME=aibook          the PM2 process name
#   PORT=6000                the port aibook listens on

set -euo pipefail

PYTHON="${PYTHON:-python3}"
PM2_NAME="${PM2_NAME:-aibook}"
PORT="${PORT:-6000}"
PIP=("$PYTHON" -m pip)

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
NOTE="Nothing was installed or restarted."
fail() { printf '\n\033[31mSTOPPED: %s\033[0m\n%s\n' "$*" "$NOTE" >&2; exit 1; }

[ -f app/server/api.py ] && [ -d alwaraq_voice ] || fail "run this from the book-api folder (where app/ and alwaraq_voice/ are)"
grep -q "alwaraq_voice" app/server/api.py || fail "app/server/api.py has no voice routes yet: git pull the voice code first"

say "1/6 Checks"
command -v pm2 >/dev/null || fail "pm2 not found"
pm2 describe "$PM2_NAME" >/dev/null 2>&1 || fail "no PM2 process named '$PM2_NAME' (set PM2_NAME=...)"

PYVER="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Python used for aibook: $("$PYTHON" -c 'import sys; print(sys.executable)') ($PYVER)"
echo "PM2 runs aibook with:   $(pm2 jlist 2>/dev/null | "$PYTHON" -c "import json,sys; p=[x for x in json.load(sys.stdin) if x.get('name')=='$PM2_NAME']; print(p[0]['pm2_env'].get('exec_interpreter','?') if p else '?')" 2>/dev/null || echo '?')"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || fail "Python $PYVER is too old: Pipecat needs 3.11 or newer. aibook has to move to a newer Python first (see alwaraq_voice/README.md, Deploy, step 1)."

AVAIL_MB="$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)"
echo "Memory available: ${AVAIL_MB} MB (voice needs about 1500 MB more)"
if [ "$AVAIL_MB" -lt 1500 ] && [ "${FORCE:-0}" != "1" ]; then
  fail "less than 1500 MB of memory available; move to a bigger Lightsail plan, or re-run with FORCE=1 to continue anyway"
fi

FREE_DISK_MB="$(df -Pm . | awk 'NR==2 {print $4}')"
echo "Disk free: ${FREE_DISK_MB} MB"
[ "$FREE_DISK_MB" -ge 3000 ] || fail "less than 3 GB of free disk for the packages"

say "2/6 Backing up the installed packages"
BACKUP="$HOME/aibook-freeze-before-voice-$(date +%Y%m%d-%H%M%S).txt"
"${PIP[@]}" freeze > "$BACKUP"
echo "Saved: $BACKUP"
echo "To roll back the packages later:  ${PIP[*]} install -r $BACKUP"

say "3/6 Installing the voice packages"
NOTE="aibook was not restarted. To undo any packages installed so far: ${PIP[*]} install -r $BACKUP"
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "PyTorch not installed: installing the CPU-only build (the default Linux build is several GB of CUDA)"
  "${PIP[@]}" install torch --index-url https://download.pytorch.org/whl/cpu || fail "installing CPU PyTorch failed (see the pip error above)"
fi
"${PIP[@]}" install "pipecat-ai[webrtc,openai,silero]==1.18.0" "sentence-transformers>=5.4" \
  || fail "pip install failed (see the error above). If it says 'externally-managed-environment', aibook runs on the system Python: set PYTHON to the venv's python, or ask before using --break-system-packages"
"${PIP[@]}" check || echo "(pip check reported the issues above; compare with the package list saved in $BACKUP)"
"$PYTHON" -c "import pipecat.transports.smallwebrtc.connection, sentence_transformers, aiortc" \
  || fail "the voice packages do not import"

say "4/6 Restarting $PM2_NAME"
NOTE="The packages stay installed; the rest of the API runs with or without voice."
pm2 restart "$PM2_NAME"

say "5/6 Waiting for the voice routes (the embedding model takes ~20 s to load)"
OK=""
for _ in $(seq 1 45); do
  if BODY="$(curl -fsS "http://127.0.0.1:$PORT/alwaraq-voice/health" 2>/dev/null)"; then OK=1; break; fi
  sleep 2
done
if [ -z "$OK" ]; then
  echo "No answer from /alwaraq-voice/health. Last log lines:"
  pm2 logs "$PM2_NAME" --lines 40 --nostream || true
  fail "voice did not come up (the rest of the API may still be running: check https://evai.in/)"
fi
echo "$BODY"
echo "$BODY" | grep -q '"configured":true' || echo "WARNING: configured=false -> OPENAI_API_KEY is missing from book-api/.env; add it and run: pm2 restart $PM2_NAME"
curl -fsS "http://127.0.0.1:$PORT/alwaraq-voice/books/331" && echo

say "6/6 One step left, in the AWS console (it cannot be done from inside the server)"
RANGE="$(cat /proc/sys/net/ipv4/ip_local_port_range 2>/dev/null | awk '{print $1"-"$2}')"
cat <<EOF
Lightsail console -> this instance -> Networking -> IPv4 firewall -> Add rule:
    Application: Custom    Protocol: UDP    Port range: ${RANGE:-32768-60999}
(and the same under IPv6 if IPv6 is enabled). Without it, calls connect but no audio is heard.

Done. Voice is served at https://evai.in/alwaraq-voice/
EOF
