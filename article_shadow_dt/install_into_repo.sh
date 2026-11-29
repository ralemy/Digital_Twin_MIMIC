#!/usr/bin/env bash
# Copy the shadow-digital-twin study code from article_shadow_dt/ to the places the code expects
# at the repository root: mon/, config/mon/ and jobs/mon/.
#
# Why copy: the study's scripts are run from the repository root (python -m mon.<module>,
# sbatch jobs/mon/<job>.sh) and read config/mon/*.yaml by relative path. The external-validation
# scripts also refuse to score eICU-CRD or HiRID unless mon/ and config/ are committed, clean,
# and tagged (see README.md, "Freeze tags"), so the files must be real, tracked files at the root,
# not symlinks.
#
#   bash article_shadow_dt/install_into_repo.sh        # from the repository root
#
# It refuses to overwrite an existing mon/, config/mon/ or jobs/mon/ that differs from this copy.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/article_shadow_dt"
cd "$ROOT"
for pair in "mon:mon" "config/mon:config/mon" "jobs/mon:jobs/mon"; do
  from="$SRC/${pair%%:*}"; to="$ROOT/${pair##*:}"
  if [ -e "$to" ] && ! diff -rq -x __pycache__ "$from" "$to" >/dev/null; then
    echo "refusing: $to exists and differs from $from" >&2; exit 1
  fi
  mkdir -p "$to"
  cp -R "$from/." "$to/"
  echo "installed ${pair##*:}/"
done
echo
echo "Next (see README.md): commit mon/ config/mon/ jobs/mon/ on a local branch, then create the"
echo "freeze tags on that commit before running the external-validation jobs:"
echo "  git checkout -b shadow-dt && git add mon config/mon jobs/mon && git commit -m 'shadow digital twin study code'"
echo "  git tag mon-freeze-ext-v1 && git tag mon-freeze-ext-v2"
