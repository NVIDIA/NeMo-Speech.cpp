# llama.cpp and ggml patches

ggml comes from the `llama.cpp` submodule, which is pinned to an upstream commit
and never modified. This directory holds the project's changes to it: one patch
file per change, applied in the order `series` lists them.

## Builds

CMake applies the series automatically. With `NEMO_SPEECH_GGML_PATCHED=ON` (the
default, and the `cuda-*` and `cpu-*` presets) it copies the submodule to
`<build>/_deps/llama.cpp`, applies these patches, and builds ggml and llama.cpp
from the copy. It refreshes the copy only when a patch or the pinned commit
changes, and rewrites only the files whose content changed, so an edit to one
patch recompiles only what that edit affects.

- `-DNEMO_SPEECH_GGML_PATCHED=OFF` builds the pristine submodule (the `metal-*`
  and `vulkan-*` presets do this).
- `-DNEMO_SPEECH_LLAMA_CPP_SOURCE_DIR=<dir>` builds `<dir>` as-is.

The environment variables the patches read are listed in
[docs/development/diagnostics.md](../docs/development/diagnostics.md).

## Patch files

Each patch is a commit exported with `git format-patch`, trimmed to the author,
the subject, the description and the diff:

```
From: Prabhsimran Singh <prabhsimrans@nvidia.com>
Subject: ggml-cuda: flatten PAD launches for large batches

PAD launched ne1 x (ne2*ne3) blocks, so large batches or long inputs exceeded
the 65535 grid.y/grid.z limit. Flatten the launch into grid.x.

Upstream: candidate (add test_pad cases beyond 65535).

diff --git a/ggml/src/ggml-cuda/pad.cu b/ggml/src/ggml-cuda/pad.cu
index 31cd00f77816fe6f5ffdda0428289e2aa1a25f9b..40b1b496b011eb4f85c35af3d1c29d223e2639e4 100644
...
```

- `git am` reads the header; `git apply`, which builds use, skips everything
  before the first `diff`. `export` writes the same bytes for the same commits.
- The `index` lines carry full blob IDs. Abbreviated IDs lengthen as a
  repository grows, so full ones keep the export identical in every clone.
  They also let `git am -3` or `git apply -3` fall back to a three-way merge
  when a patch file no longer applies cleanly, for example when bringing in
  patches from another branch.
- The file name is the subject in lowercase, with every character other than
  a letter, digit, `.` or `_` replaced by `-`, cut at 100 characters.
- The subject starts with the area: `ggml:`, `ggml-cuda:`, `ggml-cpu:`, or
  `llama:`. The description says what the change does and why this project
  needs it, and ends with an `Upstream:` line: a pull request link,
  `candidate` (with what it still needs), or why it stays here. Credit merged
  work with `Co-authored-by:` lines after it.
- `series` lists the files in apply order. A patch file that `series` does not
  list, or a listed file that does not exist, fails the build and the check.
- `.greptile/` holds review-bot rules for this directory. It is not part of
  the series, and the build and the check ignore it.

Don't edit patch files by hand. Change the commits and run `export`: CI runs
`scripts/llama-patches.sh check`, which fails when the files differ from what
`export` writes.

## Where a change goes

A release of llama.cpp moves the lines around every edit that the series makes
to an upstream file, and reuses the names and slots that the series borrows.
Keep both small, in this order of preference:

1. Code that needs only `llama.h`, `llama-serving.h` and ggml's public headers
   belongs in this repository, not in a patch (the speech-LLM drafters in
   `src/speechlm/salm_drafter.cpp`).
2. An operation or a graph fusion that only this project uses is a custom op
   (`ggml_custom_op_ext`) or a registered fusion pass with its kernels in
   `kernels/cuda`. An op that also runs on the CPU registers a CPU function
   for its id (`ggml_cpu_register_custom_op`, `kernels/cpu`). Do not add
   entries to upstream's op enum, and do not store data in the source slots
   or parameters of an upstream op. When the op needs a changed copy of an
   upstream kernel, copy that kernel into `kernels/cuda`, name its origin in
   the file header and list it in `THIRD_PARTY_NOTICES.md`
   (`kernels/cuda/ssm_scan_packed.cu`).
3. A function or type that a patch adds goes in a file the series owns: the
   `<name>.nemo.inc` file that the upstream file includes at its end, or a
   new file. `include/llama-serving.h` declares the serving API.
4. An edit inside an upstream function is the last resort. Call a helper from
   one line, and do not put that line at the end of a `switch`, a list or a
   chain of checks, where upstream adds its own lines.

## Working on the patches

`scripts/llama-patches.sh edit` creates `.deps/llama.cpp-patches`, a worktree of
the `llama.cpp` submodule at the pinned commit with one commit per patch. Build
against it and use ordinary git there; its commits never leave the worktree.

```sh
scripts/llama-patches.sh edit
cmake --preset cuda-asr -DNEMO_SPEECH_LLAMA_CPP_SOURCE_DIR=$PWD/.deps/llama.cpp-patches
cd .deps/llama.cpp-patches
```

On Windows, run the script from Git Bash, which Git for Windows installs; it
prints the worktree path in the `C:/...` form CMake expects. Builds need no
script on any platform.

Then, in the worktree:

- **Change a patch:** edit, build, test, then
  `git commit -a --fixup=<commit of that patch>` and
  `git rebase -i --autosquash <pinned commit>`.
- **Add a patch:** commit on top (or move it with `git rebase -i`). Its commit
  message becomes the patch description; follow the conventions above.
- **Reword, reorder, split, merge or drop patches:** `git rebase -i <pinned commit>`.
- **Finish:** from the repository root, `scripts/llama-patches.sh export`
  rewrites `patches/` and `series`, and `scripts/llama-patches.sh done` removes
  the worktree (it refuses while the worktree has unexported changes). Commit
  the `patches/` changes together with the source changes that need them.

`scripts/llama-patches.sh diff` prints a `git range-diff` between the committed
series and the working tree, patch by patch, which is easier to review than a
diff of patch files.

When two branches both add a patch, both edit the end of `series`, so the merge
conflicts there on purpose: keep both lines in the order that applies, then run
`scripts/llama-patches.sh check`.

## Updating llama.cpp

We track `ggml-org/llama.cpp`'s bi-weekly stable releases (`vX.Y.Z` tags).

```sh
scripts/llama-patches.sh dry-run                  # preview conflicts against latest vX.Y.Z release
scripts/llama-patches.sh dry-run master           # or preview against upstream master
scripts/llama-patches.sh rebase                   # pins llama.cpp to latest vX.Y.Z release (or pass <ref>)
# resolve conflicts in .deps/llama.cpp-patches (uses zdiff3 markers), build, test
scripts/llama-patches.sh export
scripts/llama-patches.sh done
```

`dry-run` leaves a conflicted patch out, so a later patch that changes the same
files can fail only because that patch is missing. The report marks those; the
unmarked conflicts are the ones with upstream.

To inspect an in-progress rebase or roll it back cleanly (removing the scratch
worktree and restoring `llama.cpp` to `HEAD`'s pin):

```sh
scripts/llama-patches.sh status
scripts/llama-patches.sh abort
```

`abort` first ends a rebase that is in progress, as `git rebase --abort` does, so
conflict resolutions that have not been continued are discarded. After that it
keeps a worktree that has uncommitted changes or commits that are not in
`patches/`, as `done` does. `abort --force` discards them.

Patches that upstream has absorbed become empty and are dropped automatically
during `rebase`; `export` lists what was removed. Aim to update on each
bi-weekly release (or at least monthly): the longer the pin sits, the more the
series conflicts.

A clean rebase can still change behavior, and the unit tests do not see it:

- When upstream narrows a backend's `supports_op`, a patched op, or a node that
  first-party code builds, silently falls back to the CPU.
- When upstream gives a meaning to an op's source slot or parameter that a patch
  also uses, the kernel reads the patch's data as its own.

After an update, run `test-backend-ops` and
[`check_backend_coverage`](../docs/development/diagnostics.md#backend-coverage),
and run the models with real weights and compare outputs against the previous
pin. For the speech-LLM path,
[`tests/ci/salm_concurrency_check.py`](../tests/ci/salm_concurrency_check.py)
transcribes different clips one at a time and several at once in each decoder
configuration; `ctest` registers it as `salm_concurrency` when
`NEMO_SPEECH_TEST_SALM_MODEL` and `NEMO_SPEECH_TEST_SALM_AUDIO_DIR` are set at
configure time.
