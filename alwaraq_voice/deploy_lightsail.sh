#!/usr/bin/env bash
# Enable Alwaraq Voice on the Lightsail server. Run it from the book-api folder
# AFTER `git pull` (the pulled code already runs fine without voice: the voice
# routes are simply skipped until pipecat-ai is installed):
#
#     cd ~/ev-ai/book-api && git pull && bash alwaraq_voice/deploy_lightsail.sh
#
# It checks the server first and changes nothing if a check fails. Then it backs
# up the installed packages, installs Pipecat into the Python that runs aibook
# while holding the existing app's packages at their versions, and undoes the
# install by itself if anything that imported before stops importing. Then it
# restarts aibook and checks /alwaraq-voice/health.
#
# Options (environment variables):
#   PYTHON=/path/to/python   the Python that runs aibook (default: python3)
#   PM2_NAME=aibook          the PM2 process name
#   PORT=6000                the port aibook listens on
#   ALLOW_NEW_CONFLICTS=1    keep the install even if `pip check` shows new conflicts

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
echo "Memory available: ${AVAIL_MB} MB (voice adds about 150 MB, plus about 10-20 MB per active call; it reuses the embedding model aibook already loads)"
if [ "$AVAIL_MB" -lt 500 ] && [ "${FORCE:-0}" != "1" ]; then
  fail "less than 500 MB of memory available; move to a bigger Lightsail plan, or re-run with FORCE=1 to continue anyway"
fi

FREE_DISK_MB="$(df -Pm . | awk 'NR==2 {print $4}')"
echo "Disk free: ${FREE_DISK_MB} MB"
[ "$FREE_DISK_MB" -ge 3000 ] || fail "less than 3 GB of free disk for the packages"

say "2/6 Backing up the installed packages"
BACKUP="$HOME/aibook-freeze-before-voice-$(date +%Y%m%d-%H%M%S).txt"
"${PIP[@]}" freeze > "$BACKUP"
echo "Saved: $BACKUP"
WORK="$(mktemp -d)"
grep -vE '^-e | @ ' "$BACKUP" > "$WORK/restore.txt" || true

# Modules the existing app imports. Whatever imports now must still import after.
PROBE='
import importlib, sys
mods = """openai numpy pydantic aiohttp PIL fastapi uvicorn starlette psycopg2 pgvector tiktoken
torch transformers sentence_transformers chromadb langchain langchain_core langchain_community
langchain_openai langchain_huggingface langchain_postgres langchain_chroma langchain_groq
langchain_text_splitters google.cloud.vision google.api_core""".split()
for m in mods:
    try:
        importlib.import_module(m); print(m)
    except BaseException:
        pass
'
"$PYTHON" -c "$PROBE" 2>/dev/null | sort > "$WORK/imports-before.txt"
grep -qx sentence_transformers "$WORK/imports-before.txt" \
  || fail "sentence_transformers does not import in this Python even before installing anything (run: $PYTHON -c 'import sentence_transformers')"
# Compare conflicts without the installed version ("..., but you have X 1.2"), so a
# conflict that existed before does not count as new when the version moves.
"${PIP[@]}" check 2>/dev/null | sed 's/, but you have .*//' | sort > "$WORK/check-before.txt" || true

# Hold the existing app's packages where they are. Pipecat only needs openai>=1.74,
# numpy>=1.26.4, protobuf>=5.29.6 and pydantic>=2.10.6, so openai/numpy/protobuf
# stay within their current major version and the ML / LangChain stack is pinned.
"$PYTHON" - "$BACKUP" > "$WORK/constraints.txt" <<'PY'
import re, sys
pin_exact = re.compile(r"^(torch|torchvision|torchaudio|transformers|sentence-transformers|tokenizers|"
                       r"huggingface-hub|safetensors|chromadb|langchain.*|fastapi|starlette|uvicorn|"
                       r"tiktoken|pgvector|psycopg2.*|google-.*|grpcio.*|opentelemetry-.*)$")
for line in open(sys.argv[1]):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
    if not m:
        continue
    name, ver = m.group(1).lower().replace("_", "-"), m.group(2)
    major = int(re.match(r"\d+", ver).group()) if re.match(r"\d+", ver) else None
    if pin_exact.match(name):
        print(f"{name}=={ver}")
    elif name in ("openai", "numpy") and major is not None:
        print(f"{name}<{major + 1}")
    elif name == "protobuf" and major is not None:
        print(f"protobuf<{max(major, 5) + 1}")
PY
echo "Holding $(wc -l < "$WORK/constraints.txt") existing packages in place (list: $WORK/constraints.txt)"

rollback() {
  echo; echo "Rolling the packages back to $BACKUP ..."
  "${PIP[@]}" install --no-deps -q -r "$WORK/restore.txt" || true
  "${PIP[@]}" freeze 2>/dev/null | "$PYTHON" -c '
import re, sys
norm = lambda s: re.split(r"[=<> @]", s.strip(), maxsplit=1)[0].lower().replace("_", "-")
old = {norm(l) for l in open(sys.argv[1]) if l.strip() and not l.startswith("-e")}
print(" ".join(n for n in (norm(l) for l in sys.stdin if l.strip() and not l.startswith("-e")) if n not in old))
' "$BACKUP" > "$WORK/added.txt"
  [ -s "$WORK/added.txt" ] && [ -n "$(tr -d ' \n' < "$WORK/added.txt")" ] && "${PIP[@]}" uninstall -y -q $(cat "$WORK/added.txt") || true
  if "$PYTHON" -c "import sentence_transformers" 2>/dev/null; then echo "Rolled back: packages are as they were."
  else echo "WARNING: sentence_transformers still does not import after the rollback; send this output to the developer"; fi
}

say "3/6 Installing Pipecat"
NOTE="aibook was not restarted."
if ! "${PIP[@]}" install -c "$WORK/constraints.txt" "pipecat-ai[webrtc,openai,silero]==1.18.0"; then
  rollback
  fail "Pipecat cannot be installed without changing a package the existing app relies on (see the pip error above). Nothing was changed. Send this output to the developer."
fi

"$PYTHON" -c "$PROBE" 2>/dev/null | sort > "$WORK/imports-after.txt"
BROKEN="$(comm -23 "$WORK/imports-before.txt" "$WORK/imports-after.txt" | tr '\n' ' ')"
"${PIP[@]}" check 2>/dev/null | sed 's/, but you have .*//' | sort > "$WORK/check-after.txt" || true
NEWCONFLICTS="$(comm -13 "$WORK/check-before.txt" "$WORK/check-after.txt" | grep -v '^No broken' || true)"
VOICE_OK=1; "$PYTHON" -c "import pipecat.transports.smallwebrtc.connection, aiortc, sentence_transformers" || VOICE_OK=""

if [ -n "$BROKEN" ] || [ -z "$VOICE_OK" ] || { [ -n "$NEWCONFLICTS" ] && [ "${ALLOW_NEW_CONFLICTS:-0}" != "1" ]; }; then
  [ -n "$BROKEN" ] && echo "These imported before and do not now: $BROKEN"
  [ -z "$VOICE_OK" ] && echo "The voice packages do not import (error above)."
  [ -n "$NEWCONFLICTS" ] && { echo "New dependency conflicts:"; echo "$NEWCONFLICTS"; }
  rollback
  fail "the install was undone. Send this output to the developer."
fi
echo "Existing packages still import: $(tr '\n' ' ' < "$WORK/imports-after.txt")"
[ -n "$NEWCONFLICTS" ] && { echo "Accepted new conflicts (ALLOW_NEW_CONFLICTS=1):"; echo "$NEWCONFLICTS"; }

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
