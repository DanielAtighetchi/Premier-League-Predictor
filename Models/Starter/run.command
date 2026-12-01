#!/bin/zsh
# Prefer an isolated environment; otherwise use a working local NumPy installation.
cd -- "${0:A:h}" || exit 1
task_python=""
for task_candidate in "$PWD/.venv/bin/python3" "$(command -v python3)" "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"; do
  if [[ -x "$task_candidate" ]] && "$task_candidate" -c 'import numpy' >/dev/null 2>&1; then
    task_python="$task_candidate"
    break
  fi
done
if [[ -z "$task_python" ]]; then
  print "A working NumPy installation is needed. Follow the setup instructions in README.md."
  exit 1
fi
if (( $# == 0 )); then
  print "Premier League learning project"
  print "1) Download real match data (internet required)"
  print "2) Train and compare models (local)"
  print "3) Show teams"
  print "4) Predict a match scenario"
  read "task_choice?Choose 1, 2, 3 or 4: "
  case "$task_choice" in
    1) "$task_python" start.py download ;;
    2) "$task_python" start.py train ;;
    3) "$task_python" start.py teams ;;
    4)
      read "task_home?Home team (exact name from option 3): "
      read "task_away?Away team: "
      read "task_date?Match date (YYYY-MM-DD): "
      "$task_python" start.py predict --home "$task_home" --away "$task_away" --date "$task_date"
      ;;
    *) print "No action selected." ;;
  esac
  read "task_done?Press Return to close. "
else
  exec "$task_python" start.py "$@"
fi
