#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Maintain the llama.cpp/ggml patch series in patches/.
#
# Builds apply the series automatically (cmake/llama_cpp.cmake); this script is
# only for changing it. It turns the series into one commit per patch inside a
# scratch worktree of the llama.cpp submodule, where it can be edited with plain
# git, and writes it back to patches/. Those scratch commits never leave the
# worktree; what you commit in this repository is patches/series and the
# patches/*.patch files it lists, in apply order.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/llama-patches.sh COMMAND

  edit              Create .deps/llama.cpp-patches: the pinned llama.cpp with one
                    commit per patch. Edit and build against it with
                      -DNEMO_SPEECH_LLAMA_CPP_SOURCE_DIR=$PWD/.deps/llama.cpp-patches
                    and fold changes into a patch with
                      git commit --fixup=<patch commit> && git rebase -i --autosquash <pin>
  export            Write the worktree's commits back to patches/.
  rebase [REF]      Move the series to another llama.cpp ref (default:
                    latest-release, resolving the newest vX.Y.Z tag on origin)
                    and pin the submodule there. Resolve conflicts in the
                    worktree with git (rebase --continue), then run export.
  dry-run [REF]     Preview applying patches/series against an upstream ref
                    (default: latest-release) without modifying the submodule
                    or worktree. Exits 0 if clean, 1 if any patch conflicts.
                    A conflicted patch is left out, so a later patch that
                    changes the same files can fail only for that reason; the
                    report marks those.
  status            Show the pinned llama.cpp commit/tag, patch count, and
                    scratch worktree / rebase state.
  abort [--force]   Abort an in-progress rebase, remove the scratch worktree,
                    and restore llama.cpp to HEAD's committed pin. Keeps a
                    worktree that has unexported changes unless --force is
                    passed.
  check             Verify that the series applies to the pinned commit and that
                    exporting it reproduces patches/ byte for byte.
  diff [REV]        Show a range-diff of patches/ against the series at REV
                    (default: HEAD), for reviewing a change to the series.
  done [--force]    Remove the scratch worktree (refuses if it has unexported
                    changes unless --force is passed).
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="${ROOT}/llama.cpp"
PATCHES="${ROOT}/patches"
WORK="${ROOT}/.deps/llama.cpp-patches"

# Identity for the scratch commits. It never appears in patches/.
export GIT_COMMITTER_NAME="llama-patches" GIT_COMMITTER_EMAIL="llama-patches@localhost"

die() {
    echo "llama-patches: $*" >&2
    exit 1
}

llama() {
    git -C "${LLAMA}" "$@"
}

pin() {
    llama rev-parse HEAD
}

committed_pin() {
    git -C "${ROOT}" ls-tree HEAD llama.cpp | awk '{print $3}'
}

describe_commit() {
    local sha="$1" tag
    tag="$(llama describe --tags --exact-match "${sha}" 2>/dev/null || true)"
    if [ -n "${tag}" ]; then
        printf '%s (%s)' "${sha:0:12}" "${tag}"
    else
        printf '%s' "${sha:0:12}"
    fi
}

# upstream_url: canonical upstream URL from .gitmodules (avoids stale local-path
# origins in linked worktrees), overridable via LLAMA_PATCHES_REMOTE.
upstream_url() {
    if [ -n "${LLAMA_PATCHES_REMOTE:-}" ]; then
        printf '%s' "${LLAMA_PATCHES_REMOTE}"
        return 0
    fi
    local url
    url="$(git config -f "${ROOT}/.gitmodules" --get submodule.llama.cpp.url 2>/dev/null || true)"
    printf '%s' "${url:-origin}"
}

# resolve_latest_release: newest vX.Y.Z stable release tag on upstream.
resolve_latest_release() {
    local remote
    remote="$(upstream_url)"
    llama ls-remote --tags --refs "${remote}" 'refs/tags/v[0-9]*.[0-9]*.[0-9]*' \
        | awk '{sub("refs/tags/", "", $2); print $2}' \
        | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' \
        | awk '{v=substr($0, 2); split(v, a, "."); printf "%d %d %d %s\n", a[1], a[2], a[3], $0}' \
        | sort -k1,1n -k2,2n -k3,3n \
        | tail -n 1 \
        | awk '{print $4}' \
        || true # no tag or no network: the caller reports the empty result
}

# resolve_target REF: resolves REF (or "latest-release") into RESOLVED_REF and
# RESOLVED_SHA (always dereferenced to a commit SHA, handling annotated tags).
resolve_target() {
    local ref="$1" remote
    remote="$(upstream_url)"
    RESOLVED_REF="${ref}"
    if [ "${ref}" = "latest-release" ]; then
        RESOLVED_REF="$(resolve_latest_release)"
        [ -n "${RESOLVED_REF}" ] || die "could not resolve latest vX.Y.Z release tag from ${remote}"
    fi
    if [ "${RESOLVED_REF}" = "HEAD" ]; then
        RESOLVED_SHA="$(pin)"
        return 0
    fi
    # Prefer fetching from upstream so moving refs (e.g. master) and newly cut
    # tags are fresh; fall back to local objects for offline commits/tags.
    if [[ "${RESOLVED_REF}" =~ ^[0-9a-f]{40}$ ]] \
        && RESOLVED_SHA="$(llama rev-parse --verify --quiet "${RESOLVED_REF}^{commit}")"; then
        return 0
    fi
    if llama fetch --quiet "${remote}" "${RESOLVED_REF}" 2>/dev/null; then
        RESOLVED_SHA="$(llama rev-parse 'FETCH_HEAD^{commit}')"
        return 0
    fi
    # A ref that only the submodule's own remote has, for example on a fork.
    if [ "${remote}" != "origin" ] && llama fetch --quiet origin "${RESOLVED_REF}" 2>/dev/null; then
        RESOLVED_SHA="$(llama rev-parse 'FETCH_HEAD^{commit}')"
        return 0
    fi
    if RESOLVED_SHA="$(llama rev-parse --verify --quiet "${RESOLVED_REF}^{commit}")"; then
        return 0
    fi
    die "could not resolve ref '${RESOLVED_REF}' from ${remote}, from the submodule's origin or locally"
}

# series_files DIR: the patches DIR/series lists, in apply order. Every *.patch in
# DIR must be listed, so a new patch cannot be silently left out.
series_files() {
    local dir="$1" name path listed=" "
    [ -f "${dir}/series" ] || die "missing ${dir}/series"
    while IFS= read -r name || [ -n "${name}" ]; do
        name="${name%%#*}"
        name="$(printf '%s' "${name}" | tr -d '[:space:]')"
        [ -n "${name}" ] || continue
        [ -f "${dir}/${name}" ] || die "${dir}/series lists ${name}, which does not exist"
        listed="${listed}${name} "
        printf '%s\n' "${dir}/${name}"
    done < "${dir}/series"
    for path in "${dir}"/*.patch; do
        [ -e "${path}" ] || continue
        case "${listed}" in
            *" $(basename "${path}") "*) ;;
            *) die "${path} is not listed in ${dir}/series" ;;
        esac
    done
}

# add_series DIR BASE [PATCH_DIR]: a detached worktree at BASE with the series as commits.
add_series() {
    local dir="$1" base="$2" patch_dir="${3:-${PATCHES}}" path listing
    local -a series=()
    listing="$(series_files "${patch_dir}")"
    while IFS= read -r path; do
        [ -n "${path}" ] && series+=("${path}")
    done <<< "${listing}"
    llama worktree add --quiet --detach "${dir}" "${base}"
    if [ "${#series[@]}" -ne 0 ] && ! git -C "${dir}" am --quiet --keep "${series[@]}"; then
        die "the series does not apply to ${base}; see ${dir} (git am --show-current-patch)"
    fi
}

# write_series DIR BASE OUT: one <lowercased subject>.patch per commit plus OUT/series, with
# every format-patch option that could vary pinned. Each header keeps only From: and
# Subject: (unfolded onto one line).
write_series() {
    local dir="$1" base="$2" out="$3" tmp path name listed=" "
    git -C "${dir}" merge-base --is-ancestor "${base}" HEAD \
        || die "${dir} is not based on the pinned llama.cpp commit ${base}"
    tmp="$(mktemp -d)"
    git -C "${dir}" \
        -c diff.noprefix=false -c diff.mnemonicPrefix=false -c diff.relative=false \
        -c diff.algorithm=myers -c diff.indentHeuristic=true -c diff.renames=true \
        -c format.signature= -c format.thread=false -c format.notes=false \
        -c format.coverLetter=false -c format.from=false -c format.useAutoBase=false \
        -c format.suffix=.patch -c format.filenameMaxLength=100 \
        format-patch --quiet --zero-commit --no-signature --keep-subject --no-stat \
        --full-index --no-base -o "${tmp}" "${base}..HEAD"
    mkdir -p "${out}"
    printf '%s\n' "# Apply order for the patches in this directory (scripts/llama-patches.sh export)." \
        > "${tmp}/series"
    for path in "${tmp}"/*.patch; do
        [ -e "${path}" ] || continue
        name="$(basename "${path}")"
        name="$(printf '%s' "${name#[0-9][0-9][0-9][0-9]-}" | tr '[:upper:]' '[:lower:]')"
        case "${listed}" in
            *" ${name} "*) rm -rf "${tmp}"; die "two patches would be named ${name}; change one subject" ;;
        esac
        listed="${listed}${name} "
        trim_header < "${path}" > "${tmp}/${name}"
        rm "${path}"
        printf '%s\n' "${name}" >> "${tmp}/series"
    done
    for path in "${out}"/*.patch; do
        [ -e "${path}" ] || continue
        case "${listed}" in
            *" $(basename "${path}") "*) ;;
            *) rm -f "${path}" ;;
        esac
    done
    # Rewrite only what changed, so unchanged patch files keep their history.
    for path in "${tmp}"/*.patch "${tmp}/series"; do
        [ -e "${path}" ] || continue
        cmp -s "${path}" "${out}/$(basename "${path}")" || cp "${path}" "${out}/"
    done
    rm -rf "${tmp}"
}

# trim_header: drop the mbox separator and Date: from a format-patch header and
# unfold its continuation lines.
trim_header() {
    awk '
        NR == 1 && /^From [0-9a-f]+ Mon Sep 17 00:00:00 2001$/ { next }
        body { print; next }
        /^[ \t]/ { held = held $0; next }
        { if (held != "") print held; held = "" }
        /^$/ { body = 1; print; next }
        /^Date: / { next }
        { held = $0 }
        END { if (held != "") print held }
    '
}

subjects() {
    awk 'FNR == 1 { header = 1 } /^$/ { header = 0 } header && sub(/^Subject: /, "")' \
        "$1"/*.patch 2>/dev/null | sort
}

scratch_trees=()
cleanup() {
    local tree
    for tree in "${scratch_trees[@]+"${scratch_trees[@]}"}"; do
        llama worktree remove --force "${tree}" >/dev/null 2>&1 || true
        rm -rf "$(dirname "${tree}")"
    done
}
trap cleanup EXIT

# scratch_series VAR BASE [PATCH_DIR]: a temporary series worktree, removed on exit.
scratch_series() {
    local scratch_tree
    scratch_tree="$(mktemp -d)/tree"
    scratch_trees+=("${scratch_tree}")
    add_series "${scratch_tree}" "$2" "${3:-${PATCHES}}"
    printf -v "$1" '%s' "${scratch_tree}"
}

# series_base DIR: the commit that the series in DIR is based on: the submodule's pin or
# HEAD's committed pin, whichever is nearer. Prints nothing if it is based on neither.
series_base() {
    local dir="$1" base n best="" best_n=""
    for base in "$(pin)" "$(committed_pin)"; do
        git -C "${dir}" merge-base --is-ancestor "${base}" HEAD 2>/dev/null || continue
        n="$(git -C "${dir}" rev-list --count "${base}..HEAD")"
        if [ -z "${best}" ] || [ "${n}" -lt "${best_n}" ]; then
            best="${base}"
            best_n="${n}"
        fi
    done
    printf '%s' "${best}"
}

# unexported DIR BASE: what DIR holds that patches/ does not, or nothing. Removing DIR loses it.
unexported() {
    local dir="$1" base="$2" out
    if [ -n "$(git -C "${dir}" status --porcelain)" ]; then
        echo "uncommitted changes"
        return 0
    fi
    if [ -z "${base}" ] || ! git -C "${dir}" merge-base --is-ancestor "${base}" HEAD 2>/dev/null; then
        echo "a series that is not based on the pinned llama.cpp commit"
        return 0
    fi
    out="$(mktemp -d)"
    write_series "${dir}" "${base}" "${out}"
    diff -rq "${PATCHES}" "${out}" --exclude='*.md' --exclude='.greptile' >/dev/null \
        || echo "commits that are not exported to patches/"
    rm -rf "${out}"
}

[ -e "${LLAMA}/.git" ] || die "llama.cpp submodule is not initialized; run: git submodule update --init llama.cpp"

case "${1:-}" in
    edit)
        [ ! -e "${WORK}" ] || die "${WORK} already exists; run export or done first"
        mkdir -p "$(dirname "${WORK}")"
        add_series "${WORK}" "$(pin)"
        echo "Series applied as commits in ${WORK}."
        # Git Bash on Windows: native CMake needs C:/... rather than /c/...
        work_native="${WORK}"
        if command -v cygpath >/dev/null 2>&1; then
            work_native="$(cygpath -m "${WORK}")"
        fi
        echo "Build against it: cmake ... -DNEMO_SPEECH_LLAMA_CPP_SOURCE_DIR=${work_native}"
        echo "When done: scripts/llama-patches.sh export"
        ;;
    export)
        [ -d "${WORK}" ] || die "no worktree at ${WORK}; run edit first"
        before="$(subjects "${PATCHES}")"
        write_series "${WORK}" "$(pin)" "${PATCHES}"
        after="$(subjects "${PATCHES}")"
        count="$(find "${PATCHES}" -maxdepth 1 -name '*.patch' | wc -l | tr -d ' ')"
        echo "Wrote ${count} patches and patches/series."
        comm -23 <(printf '%s\n' "${before}") <(printf '%s\n' "${after}") | sed 's/^/  removed: /'
        comm -13 <(printf '%s\n' "${before}") <(printf '%s\n' "${after}") | sed 's/^/  added:   /'
        ;;
    rebase)
        target_arg="${2:-latest-release}"
        old="$(pin)"
        resolve_target "${target_arg}"
        new="${RESOLVED_SHA}"
        resume=""
        if [ "${new}" = "${old}" ]; then
            # An earlier run has already moved the pin: this is not a completed replay if it stopped for
            # conflicts, or before the replay started.
            if [ -d "${WORK}" ]; then
                work_git_dir="$(git -C "${WORK}" rev-parse --git-dir)"
                if [ -d "${work_git_dir}/rebase-merge" ] || [ -d "${work_git_dir}/rebase-apply" ]; then
                    die "the series in ${WORK} is still being rebased onto ${RESOLVED_REF}: resolve the conflicts (git rebase --continue) and run export, or run abort"
                fi
                if ! git -C "${WORK}" merge-base --is-ancestor "${new}" HEAD 2>/dev/null; then
                    old="$(series_base "${WORK}")"
                    [ -n "${old}" ] || die "the series in ${WORK} is based neither on ${RESOLVED_REF} nor on the committed pin; run abort"
                    resume=1
                fi
            fi
            if [ -z "${resume}" ]; then
                echo "llama.cpp is already pinned at ${RESOLVED_REF} (${old:0:12})."
                exit 0
            fi
        fi
        if [ -z "${resume}" ] && [ "${target_arg}" = "latest-release" ] \
            && llama merge-base --is-ancestor "${new}" "${old}" 2>/dev/null; then
            die "pinned commit $(describe_commit "${old}") is already ahead of ${RESOLVED_REF} (${new:0:12}); pass '${RESOLVED_REF}' explicitly to downgrade"
        fi
        [ -d "${WORK}" ] || add_series "${WORK}" "${old}"
        # Pin first, so that export uses the new base once conflicts are resolved.
        llama checkout --quiet --detach "${new}"
        echo "llama.cpp pinned at ${RESOLVED_REF} (${new:0:12}); rebasing the series in ${WORK}."
        if ! git -C "${WORK}" -c merge.conflictStyle=zdiff3 rebase --quiet --empty=drop --onto "${new}" "${old}"; then
            echo "Resolve conflicts in ${WORK} (git rebase --continue), then run export." >&2
            echo "To roll back instead: scripts/llama-patches.sh abort" >&2
            exit 1
        fi
        echo "Rebased cleanly. Build and test, then run export."
        ;;
    dry-run)
        target_arg="${2:-latest-release}"
        old="$(pin)"
        resolve_target "${target_arg}"
        new="${RESOLVED_SHA}"

        scratch_tree="$(mktemp -d)/tree"
        scratch_trees+=("${scratch_tree}")
        llama worktree add --quiet --detach "${scratch_tree}" "${new}"

        commits_ahead="n/a"
        if git -C "${scratch_tree}" merge-base --is-ancestor "${old}" "${new}" 2>/dev/null; then
            commits_ahead="$(git -C "${scratch_tree}" rev-list --count "${old}..${new}")"
        fi

        target_label="${RESOLVED_REF} (${new:0:12})"
        if [ "${target_arg}" = "latest-release" ]; then
            target_label="${RESOLVED_REF} via latest-release (${new:0:12})"
        fi
        if [ "${new}" = "${old}" ]; then
            target_label="${target_label} — already pinned"
        fi

        total=0
        clean=0
        threeway=0
        upstreamed=0
        failed=0
        dependent=0
        failed_files=" "
        rows=()

        listing="$(series_files "${PATCHES}")"
        while IFS= read -r patch; do
            [ -n "${patch}" ] || continue
            name="$(basename "${patch}")"
            total=$((total + 1))

            if git -C "${scratch_tree}" am --quiet "${patch}" >/dev/null 2>&1; then
                clean=$((clean + 1))
                rows+=("$(printf '| %2d | `%s` | clean | - |' "${total}" "${name}")")
            else
                git -C "${scratch_tree}" am --abort >/dev/null 2>&1 || true
                if git -C "${scratch_tree}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
                    upstreamed=$((upstreamed + 1))
                    rows+=("$(printf '| %2d | `%s` | upstreamed | already in target |' "${total}" "${name}")")
                elif git -C "${scratch_tree}" am --quiet --3way "${patch}" >/dev/null 2>&1; then
                    threeway=$((threeway + 1))
                    rows+=("$(printf '| %2d | `%s` | 3-way | merged cleanly |' "${total}" "${name}")")
                else
                    cfiles="$(git -C "${scratch_tree}" diff --name-only --diff-filter=U 2>/dev/null || true)"
                    if [ -z "${cfiles}" ]; then
                        cfiles="$(git -C "${scratch_tree}" apply --check "${patch}" 2>&1 \
                            | sed -n 's/^error: patch failed: \([^:]*\):.*/\1/p' | sort -u || true)"
                    fi
                    git -C "${scratch_tree}" am --abort >/dev/null 2>&1 || true

                    # failed_files: every file that an earlier conflicted patch changes. None of
                    # those changes are in the tree, so a conflict in one of these files can come
                    # from the missing patch and not from upstream.
                    overlaps_prior=1
                    [ -n "${cfiles}" ] || overlaps_prior=0
                    while IFS= read -r cf; do
                        [ -n "${cf}" ] || continue
                        case "${failed_files}" in
                            *" ${cf} "*) ;;
                            *) overlaps_prior=0 ;;
                        esac
                    done <<< "${cfiles}"
                    while IFS= read -r cf; do
                        [ -n "${cf}" ] && failed_files="${failed_files}${cf} "
                    done <<< "$(git -C "${scratch_tree}" apply --numstat "${patch}" 2>/dev/null | cut -f3)"

                    cfiles_fmt="$(printf '%s\n' "${cfiles}" | awk 'NF {printf "%s%s", (n++ ? ", " : ""), $0}')"
                    [ -n "${cfiles_fmt}" ] || cfiles_fmt="apply error"
                    note=""
                    if [ "${overlaps_prior}" -eq 1 ]; then
                        note=" (only files that an earlier conflicted patch changes)"
                        dependent=$((dependent + 1))
                    fi
                    failed=$((failed + 1))
                    rows+=("$(printf '| %2d | `%s` | **CONFLICT** | `%s`%s |' "${total}" "${name}" "${cfiles_fmt}" "${note}")")
                fi
            fi
        done <<< "${listing}"

        cat <<EOF
Pinned submodule: $(describe_commit "${old}")
Target ref:       ${target_label}
Commits ahead:    ${commits_ahead}
Summary:          ${clean} clean, ${threeway} 3-way, ${upstreamed} upstreamed, ${failed} conflicted (out of ${total} patches)
                  ${dependent} of the conflicted patches fail only in files that an earlier conflicted patch
                  changes, and can apply once that patch is resolved.

| # | Patch | Status | Details |
|---:|---|---|---|
EOF
        printf '%s\n' "${rows[@]}"
        [ "${failed}" -eq 0 ] || exit 1
        ;;
    status)
        c_pin="$(committed_pin)"
        w_pin="$(pin)"
        count="$(series_files "${PATCHES}" | wc -l | tr -d ' ')"
        echo "Pinned (HEAD):    $(describe_commit "${c_pin}")"
        if [ "${w_pin}" != "${c_pin}" ]; then
            echo "Submodule HEAD:   $(describe_commit "${w_pin}") (modified; differs from HEAD)"
        else
            echo "Submodule HEAD:   $(describe_commit "${w_pin}")"
        fi
        echo "Series patches:   ${count}"
        if [ ! -d "${WORK}" ]; then
            echo "Scratch worktree: none (${WORK})"
        else
            git_dir="$(git -C "${WORK}" rev-parse --git-dir)"
            if [ -d "${git_dir}/rebase-merge" ]; then
                msgnum="$(cat "${git_dir}/rebase-merge/msgnum" 2>/dev/null || echo "?")"
                end="$(cat "${git_dir}/rebase-merge/end" 2>/dev/null || echo "?")"
                echo "Scratch worktree: rebase in progress (${msgnum}/${end}) at ${WORK}"
            elif [ -d "${git_dir}/rebase-apply" ]; then
                echo "Scratch worktree: am/rebase in progress at ${WORK}"
            else
                work_commits="$(git -C "${WORK}" rev-list --count "${w_pin}..HEAD" 2>/dev/null || echo "?")"
                dirty=""
                if [ -n "$(git -C "${WORK}" status --porcelain)" ]; then
                    dirty=", uncommitted changes"
                fi
                echo "Scratch worktree: active (${work_commits} commits above submodule HEAD${dirty}) at ${WORK}"
            fi
        fi
        ;;
    abort)
        force="${2:-}"
        if [ -n "${force}" ] && [ "${force}" != "--force" ]; then
            usage >&2
            exit 2
        fi
        c_pin="$(committed_pin)"
        lost=""
        if [ -d "${WORK}" ]; then
            git -C "${WORK}" rebase --abort >/dev/null 2>&1 || true
            git -C "${WORK}" am --abort >/dev/null 2>&1 || true
            base="$(series_base "${WORK}")"
            if [ "${force}" != "--force" ]; then
                lost="$(unexported "${WORK}" "${base}")"
            fi
            if [ -z "${lost}" ]; then
                llama worktree remove --force "${WORK}"
                echo "Removed scratch worktree ${WORK}."
            elif [ "${base}" != "${c_pin}" ]; then
                # a series on another pin: leave that pin in place for export
                die "${WORK} has ${lost}; run export, or abort --force to discard it"
            fi
        fi
        if [ "$(pin)" != "${c_pin}" ]; then
            llama checkout --quiet --detach "${c_pin}"
            echo "Restored llama.cpp submodule to $(describe_commit "${c_pin}")."
        else
            echo "llama.cpp submodule already at $(describe_commit "${c_pin}")."
        fi
        [ -z "${lost}" ] || die "kept ${WORK}, which has ${lost}; run export, or abort --force to discard it"
        if [ -n "$(git -C "${ROOT}" status --porcelain -- patches)" ]; then
            echo "patches/ has uncommitted changes; if they belong to the aborted update, restore it with: git checkout -- patches"
        fi
        ;;
    check)
        scratch_series tree "$(pin)"
        write_series "${tree}" "$(pin)" "${tree}.out"
        if ! diff -r "${PATCHES}" "${tree}.out" --exclude='*.md' --exclude='.greptile'; then
            die "patches/ is not in exported form; run edit, export and commit the result"
        fi
        echo "patches/ applies to llama.cpp $(pin) and round-trips byte for byte."
        ;;
    diff)
        rev="${2:-HEAD}"
        git -C "${ROOT}" cat-file -e "${rev}:patches" 2>/dev/null || die "${rev} has no patches/ directory"
        old_base="$(git -C "${ROOT}" rev-parse "${rev}:llama.cpp")"
        llama cat-file -e "${old_base}^{commit}" 2>/dev/null || llama fetch --quiet origin "${old_base}"
        old_patches="$(mktemp -d)"
        scratch_trees+=("${old_patches}/none")
        git -C "${ROOT}" archive "${rev}" patches | tar -x -C "${old_patches}" --strip-components=1
        scratch_series old "${old_base}" "${old_patches}"
        scratch_series new "$(pin)"
        llama range-diff "${old_base}..$(git -C "${old}" rev-parse HEAD)" "$(pin)..$(git -C "${new}" rev-parse HEAD)"
        ;;
    done)
        [ -d "${WORK}" ] || exit 0
        if [ "${2:-}" != "--force" ]; then
            lost="$(unexported "${WORK}" "$(pin)")"
            [ -z "${lost}" ] || die "${WORK} has ${lost}; run export, or done --force"
        fi
        llama worktree remove --force "${WORK}"
        ;;
    -h|--help|help|"")
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
