#!/usr/bin/env bash
# Runs TLC on the configurations listed in expected.tsv and compares each
# outcome with the one recorded there. A configuration that is meant to fail
# must fail with the recorded error; one that is meant to pass must pass.
#
# usage: check.sh [--tier fast|all] [--workers N] [--list] [CONFIG...]
#
#   --tier fast   skip the configurations marked "slow" (the default)
#   --tier all    run every configuration
#   --workers N   TLC worker threads (default: auto)
#   --list        print the selected configurations and exit
#   CONFIG...     run only these configurations, whatever their tier
#
# The jar is $TLA2TOOLS_JAR, or .tools/tla2tools.jar next to this script.
set -u

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
jar=${TLA2TOOLS_JAR:-$here/.tools/tla2tools.jar}
manifest=$here/expected.tsv
tier=fast
workers=auto
list=0
only=()

while [ $# -gt 0 ]; do
  case $1 in
    --tier)    tier=$2; shift 2 ;;
    --workers) workers=$2; shift 2 ;;
    --list)    list=1; shift ;;
    -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*)        echo "check.sh: unknown option $1" >&2; exit 2 ;;
    *)         only+=("${1%.cfg}"); shift ;;
  esac
done
case $tier in fast|all) ;; *) echo "check.sh: unknown tier $tier" >&2; exit 2 ;; esac

# The message TLC prints for each kind of expected outcome.
message_for() {
  case $1 in
    ok)          echo "Model checking completed. No error has been found." ;;
    invariant:*) echo "Error: Invariant ${1#invariant:} is violated." ;;
    action:*)    echo "Error: Action property ${1#action:} is violated." ;;
    temporal:*,*,*) return 1 ;;
    temporal:*,*) local names=${1#temporal:}
                 echo "Error: Temporal properties ${names%,*} and ${names#*,} were violated." ;;
    temporal:*)  echo "Error: Temporal property ${1#temporal:} was violated." ;;
    deadlock)    echo "Error: Deadlock reached." ;;
    *)           return 1 ;;
  esac
}

# Every configuration in the directory must be listed, and the reverse.
status=0
listed=$(grep -v '^#' "$manifest" | awk -F'\t' 'NF {print $1}' | sort)
present=$(cd "$here" && ls ./*.cfg | sed 's#^\./##; s#\.cfg$##' | sort)
if [ "$listed" != "$present" ]; then
  echo "expected.tsv and the .cfg files disagree:" >&2
  diff <(echo "$listed") <(echo "$present") | sed -n 's/^< /  listed, no file: /p; s/^> /  file, not listed: /p' >&2
  status=1
fi
for name in ${only[@]+"${only[@]}"}; do
  if ! grep -qx "$name" <<<"$listed"; then
    echo "check.sh: $name is not in expected.tsv" >&2
    exit 2
  fi
done

selected() {
  local name=$1 its_tier=$2 o
  if [ ${#only[@]} -gt 0 ]; then
    for o in "${only[@]}"; do [ "$o" = "$name" ] && return 0; done
    return 1
  fi
  [ "$tier" = all ] || [ "$its_tier" != slow ]
}

if [ $list -eq 0 ] && [ ! -f "$jar" ]; then
  echo "check.sh: no jar at $jar (set TLA2TOOLS_JAR)" >&2
  exit 2
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/tlc-check.XXXXXX")
trap 'rm -rf "$work"' EXIT
ran=0
failed=()

while IFS=$'\t' read -r name module expected its_tier; do
  case $name in ''|'#'*) continue ;; esac
  selected "$name" "$its_tier" || continue
  if [ $list -eq 1 ]; then
    printf '%s\t%s\t%s\t%s\n' "$name" "$module" "$expected" "$its_tier"
    continue
  fi
  if ! want=$(message_for "$expected"); then
    echo "FAIL  $name: unknown expected outcome '$expected'"
    failed+=("$name"); continue
  fi

  out=$work/$name.out
  start=$SECONDS
  (cd "$here" && java -Djava.io.tmpdir="$work" -XX:+UseParallelGC \
     -cp "$jar" tlc2.TLC -workers "$workers" -noGenerateSpecTE \
     -metadir "$work/$name.meta" -config "$name.cfg" "$module.tla") >"$out" 2>&1
  took=$((SECONDS - start))
  rm -rf "$work/$name.meta"
  ran=$((ran + 1))

  # The first error decides: TLC stops at it unless told otherwise.
  got=$(grep -m1 -e '^Error:' -e '^Model checking completed' "$out")
  if [ "$got" = "$want" ]; then
    printf 'ok    %-36s %-34s %4ss\n' "$name" "$expected" "$took"
  else
    printf 'FAIL  %-36s expected: %s\n' "$name" "$want"
    printf '      %-36s got:      %s\n' "" "${got:-(no result line)}"
    tail -n 25 "$out" | sed 's/^/      | /'
    failed+=("$name")
  fi
done <"$manifest"

[ $list -eq 1 ] && exit $status
echo
if [ ${#failed[@]} -gt 0 ]; then
  echo "${#failed[@]} of $ran configurations did not give the expected result: ${failed[*]}"
  exit 1
fi
echo "all $ran configurations gave the expected result"
exit $status
