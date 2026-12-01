#!/bin/zsh
cd -- "${0:A:h}" || exit 1
task_python=""
for task_candidate in "$PWD/.venv/bin/python3" "$(command -v python3)" "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"; do
  if [[ -x "$task_candidate" ]] && "$task_candidate" -c 'import numpy' >/dev/null 2>&1; then
    task_python="$task_candidate"
    break
  fi
done
if [[ -z "$task_python" ]]; then
  print "NumPy is required. See README.md for isolated Python setup."
  exit 1
fi
if (( $# )); then
  exec "$task_python" advanced.py "$@"
fi
print "Premier League Advanced"
print "1) Train and compare the available-data model"
print "2) Predict with the available-data model"
print "3) Show exact team names"
print "4) Check which requested data inputs are available"
print "5) Train the FULL model (requires historical starting XIs and weather)"
print "6) Refresh Premier League results (internet required)"
read "task_choice?Choose 1–6: "
case "$task_choice" in
  1) "$task_python" advanced.py train --profile core ;;
  2)
    read "task_home?Home team (exact name from option 3): "
    read "task_away?Away team: "
    read "task_date?Match date (YYYY-MM-DD): "
    "$task_python" advanced.py predict --profile core --home "$task_home" --away "$task_away" --date "$task_date"
    ;;
  3) "$task_python" advanced.py teams ;;
  4) "$task_python" advanced.py status ;;
  5) "$task_python" advanced.py train --profile full ;;
  6) "$task_python" advanced.py download ;;
  *) print "No action selected." ;;
esac
read "task_done?Press Return to close. "
