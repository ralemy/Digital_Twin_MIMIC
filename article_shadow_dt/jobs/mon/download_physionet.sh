#!/bin/bash
# =============================================================================
# Monitoring study: download a PhysioNet project (or a subset of its files).
#
#   sbatch --account=$DT_ACCOUNT jobs/mon/download_physionet.sh <slug> <version> [path-regex]
#
# Examples:
#   ... download_physionet.sh eicu-crd 2.0
#   ... download_physionet.sh mimic-iv-note 2.2 '^note/radiology'   # radiology reports only
#
# Behaviour:
# - Files go to ~/physionet.org/files/<slug>/<version>/ (private home, next to MIMIC-IV).
# - The file list comes from the project's SHA256SUMS.txt. Every file is
#   verified; bad files are deleted and fetched again on resubmission.
# - The PhysioNet credentials are read from ~/.config/dt_profile.yml (mode 600)
#   straight into a mode-600 wgetrc in $SLURM_TMPDIR, removed at exit. They are
#   never printed, exported or put on a command line.
# - Nibi worker nodes have internet access, so this runs as a 1-core job.
# =============================================================================
#SBATCH --job-name=mon-download
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
SLUG="${1:?usage: download_physionet.sh <slug> <version> [path-regex]}"
VERSION="${2:?usage: download_physionet.sh <slug> <version> [path-regex]}"
FILTER="${3:-.}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$PWD"
PROFILE="${DT_PROFILE:-$HOME/.config/dt_profile.yml}"
DEST="$HOME/physionet.org/files/$SLUG/$VERSION"
BASE_URL="https://physionet.org/files/$SLUG/$VERSION/"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date): $SLUG $VERSION filter='$FILTER' =="
[ "$(stat -c %a "$PROFILE")" = 600 ] || { echo "== $PROFILE must be mode 600 ==" >&2; exit 1; }

module load StdEnv/2023 python/3.11
WGETRC_FILE="${SLURM_TMPDIR:-$(mktemp -d)}/physionet.wgetrc"
trap 'rm -f "$WGETRC_FILE"' EXIT
( umask 077
  "$REPO/.venv/bin/python" - "$PROFILE" "$WGETRC_FILE" <<'EOF'
import sys, yaml
p = (yaml.safe_load(open(sys.argv[1])) or {}).get("physionet") or {}
if not p.get("username") or not p.get("password"):
    sys.exit("physionet.username/password missing in the profile")
open(sys.argv[2], "w").write(f"http_user = {p['username']}\nhttp_password = {p['password']}\n")
EOF
)
export WGETRC="$WGETRC_FILE"

mkdir -p "$DEST" && chmod 700 "$HOME/physionet.org/files/$SLUG" && cd "$DEST"
wget -q -N "${BASE_URL}SHA256SUMS.txt" || { echo "== cannot fetch SHA256SUMS.txt (access not granted yet?) ==" >&2; exit 1; }
for f in LICENSE.txt; do wget -q -N "${BASE_URL}$f" || true; done

# Keep only lines whose path matches the filter (an awk regex on the path)
awk -v re="$FILTER" '{p=$2; sub(/^\*/,"",p); if (p ~ re) print $1"  "p}' SHA256SUMS.txt > .wanted.sums
awk '{print $2}' .wanted.sums > .wanted
echo "== $(wc -l < .wanted) files selected =="

for attempt in 1 2 3; do
    # delete files that fail the checksum
    { sha256sum --check --ignore-missing .wanted.sums 2>/dev/null || true; } | sed -n "s/: FAILED$//p" | xargs -r rm -f
    missing=$(while read -r f; do [ -f "$f" ] || echo "$f"; done < .wanted)
    [ -z "$missing" ] && break
    echo "== attempt $attempt: $(echo "$missing" | wc -l) files to fetch =="
    for f in $missing; do
        mkdir -p "$(dirname "$f")"
        wget -q -c -O "$f" "${BASE_URL}$f" || { echo "== failed: $f ==" >&2; rm -f "$f"; }
    done
done

bad=$({ sha256sum --check --ignore-missing .wanted.sums 2>/dev/null || true; } | grep -c ': FAILED$' || true)
missing=$(while read -r f; do [ -f "$f" ] || echo "$f"; done < .wanted | wc -l)
echo "== done at $(date): $(wc -l < .wanted) selected, $missing missing, $bad failed checksum; $(du -sh . | cut -f1) on disk =="
[ "$missing" = 0 ] && [ "$bad" = 0 ]
