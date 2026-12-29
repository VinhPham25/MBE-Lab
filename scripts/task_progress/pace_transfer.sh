#!/usr/bin/env bash
# Lightweight transfer: no compression and no local numerical computation.
# Usage: bash scripts/task_progress/pace_transfer.sh [user@host] [remote project]
set -euo pipefail
cd "$(dirname "$0")/../.."
pace_remote="${1:-vpham62@login-phoenix.pace.gatech.edu}"
pace_project="${2:-/storage/scratch1/3/vpham62/MBE-Lab-task-progress-20261121}"
pace_manifest="logs/task_progress_pace_transfer.txt"
pace_ssh=(ssh -o ConnectTimeout=15)
pace_rsync_ssh='ssh -o ConnectTimeout=15'
if [[ -n "${PACE_SSH_CONTROL_SOCKET:-}" ]]; then
    if [[ ! "$PACE_SSH_CONTROL_SOCKET" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
        printf 'SSH control socket must be an absolute path without spaces or shell metacharacters.\n' >&2
        exit 2
    fi
    pace_ssh+=(-S "$PACE_SSH_CONTROL_SOCKET")
    pace_rsync_ssh+=" -S $PACE_SSH_CONTROL_SOCKET"
fi
if [[ ! "$pace_project" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
    printf 'Remote project must be an absolute path containing only letters, digits, dots, underscores, slashes, and hyphens.\n' >&2
    exit 2
fi
mkdir -p logs

# Copy into an isolated directory: extra Python files in an old PACE checkout
# would change the frozen source inventory. Retain the exact original bytes.
python3 - "$pace_manifest" <<'PY'
from pathlib import Path
import json
import sys

root = Path.cwd()
study = Path('outputs/stage_e_transfer_entropy/task_progress_20261121')
protocol = json.loads((study / 'protocol.json').read_text())
if not (study / 'simulated/input_manifest.json').exists():
    raise SystemExit('Simulation input preparation is incomplete')
paths = {Path(p) for p in protocol['source_sha256']}
paths.update({Path('pace/pace_task_progress_job.sh'), Path('PACE_TASK_PROGRESS.md'),
              Path('requirements.txt'), Path('scripts/task_progress/pace_transfer.sh')})
for folder in ('code', 'scripts', 'mbe'):
    paths.update(p for p in Path(folder).rglob('*.py') if '__pycache__' not in p.parts)
paths.update(p for p in study.rglob('*') if p.is_file() and not p.name.endswith('.tmp'))
# Useful for the simulation invariant tests; it is not used to regenerate input.
audit = Path('outputs/stage_e_transfer_entropy/expert-novice/real_signed_envelope_ng_free_20261115/input_audit.json')
if audit.exists():
    paths.add(audit)
missing = [str(p) for p in paths if not p.is_file()]
if missing:
    raise SystemExit('Missing transfer files: ' + ', '.join(missing))
Path(sys.argv[1]).write_text(''.join(str(p) + '\n' for p in sorted(paths)))
print('Transfer manifest:', len(paths), 'files; exact sources, prepared signals, and completed checkpoints')
PY

if [[ "${PACE_MANIFEST_ONLY:-0}" == 1 ]]; then
    exit 0
fi
"${pace_ssh[@]}" "$pace_remote" "mkdir -p '$pace_project/logs'"
rsync -a --relative --partial --progress -e "$pace_rsync_ssh" --files-from="$pace_manifest" ./ "$pace_remote:$pace_project/"
printf '\nTransfer complete. Submit on PACE with:\n  cd %s\n  sbatch pace/pace_task_progress_job.sh\n' "$pace_project"
