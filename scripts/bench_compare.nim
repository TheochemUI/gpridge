## bench_compare.nim — A/B benchmark comparison using git worktrees.
##
## Builds and benchmarks both the base branch and the current HEAD
## in parallel using separate worktrees and isolated uv venvs, then
## compares with asv-spyglass.
##
## Each branch gets its own uv venv with full build isolation, so
## no pre-installed build deps are needed.  Venvs and worktrees are
## cleaned up automatically unless --keep-venvs is passed.
##
## Usage:
##   pixi run -e python bench            # via pixi task
##   nim r scripts/bench_compare.nim      # directly
##   nim r scripts/bench_compare.nim main # explicit base branch

import std/[os, osproc, sequtils, strutils, strformat, streams, terminal, times]

const AsvResultsDir = ".asv/results"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

proc run(cmd: string, workDir = ""): tuple[output: string, exitCode: int] =
  execCmdEx(cmd, workingDir = if workDir.len > 0: workDir else: getCurrentDir())

proc runOrDie(cmd: string, workDir = ""): string =
  let (output, code) = run(cmd, workDir)
  if code != 0:
    stderr.writeLine &"FATAL: command failed (exit {code}):\n  {cmd}\n{output}"
    quit 1
  output.strip()

proc banner(msg: string) =
  if isatty(stdout):
    styledWriteLine(stdout, fgCyan, styleBright, &">>> {msg}", resetStyle)
  else:
    echo &">>> {msg}"

proc isSepRow(s: string): bool =
  ## True when the line is a markdown table separator (only |, -, space).
  if not s.startsWith("|"): return false
  for ch in s:
    if ch notin {'-', '|', ' '}: return false
  true

proc cleanSpyglassOutput(output: string): string =
  ## Strip the long [machine/env -> machine/env] suffixes, collapse
  ## trailing whitespace, and re-fit separator rows to match.
  var lines: seq[string]
  var maxLastCol = 0

  for line in output.splitLines:
    var row = line
    # Remove [machine/env -> machine/env] suffixes
    let bracketStart = row.find(" [")
    if bracketStart > 0:
      let bracketEnd = row.rfind(']')
      if bracketEnd > bracketStart:
        let inner = row[bracketStart + 2 ..< bracketEnd]
        if " -> " in inner:
          row = row[0 ..< bracketStart] & row[bracketEnd + 1 .. ^1]
    # Collapse trailing whitespace in the last table column
    if row.endsWith("|"):
      row = row[0 .. ^2].strip(leading = false) & " |"
    # Skip stray boolean debug lines from asv-spyglass (e.g. "True True", "True False")
    let stripped = row.strip()
    if stripped.len > 0 and stripped.split(' ').allIt(it in ["True", "False"]):
      continue
    # Track last-column width of non-separator table rows
    if row.startsWith("|") and not isSepRow(row):
      let p = row.rfind('|', last = row.len - 2)
      if p > 0:
        maxLastCol = max(maxLastCol, row.len - p - 1)  # includes closing |
    lines.add(row)

  # Second pass: rebuild separator rows' last column to match data
  var fixed: seq[string]
  for line in lines:
    if isSepRow(line) and maxLastCol > 0:
      let p = line.rfind('|', last = line.len - 2)
      if p > 0:
        fixed.add(line[0 .. p] & repeat('-', maxLastCol - 1) & "|")
        continue
    fixed.add(line)
  fixed.join("\n")

# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

proc repoRoot(): string =
  runOrDie("git rev-parse --show-toplevel")

proc currentBranch(): string =
  runOrDie("git rev-parse --abbrev-ref HEAD")

proc resolveRev(rev: string): string =
  runOrDie(&"git rev-parse {rev}")

# ---------------------------------------------------------------------------
# Worktree lifecycle
# ---------------------------------------------------------------------------

proc createWorktree(path, rev: string) =
  discard runOrDie(&"git worktree add --detach {path} {rev}")

proc removeWorktree(path: string) =
  discard run(&"git worktree remove --force {path}")
  removeDir(path)

# ---------------------------------------------------------------------------
# Venv helpers
# ---------------------------------------------------------------------------

proc createVenv(path, python: string) =
  ## Create an isolated venv using uv, matching the given Python.
  discard runOrDie(&"uv venv --python {python} {path}")

proc venvPython(venvPath: string): string =
  venvPath / "bin" / "python"

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

proc main() =
  var baseBranch = "main"
  var keepVenvs = false
  for i in 1..paramCount():
    let arg = paramStr(i)
    if arg == "--keep-venvs":
      keepVenvs = true
    else:
      baseBranch = arg

  let repo = repoRoot()
  setCurrentDir(repo)

  let prSha = resolveRev("HEAD")
  let prRef = currentBranch()
  let baseSha = resolveRev(baseBranch)

  # Use the pixi Python so venvs match the project's Python version.
  let pixiPython = findExe("python")

  echo &"""
=== Benchmark comparison ===
  base : {baseBranch} ({baseSha[0..11]})
  head : {prRef} ({prSha[0..11]})
  python: {pixiPython}
"""

  # Create isolated venvs for each branch, matching pixi's Python version.
  let baseVenv = repo / ".bench-venv-base"
  let prVenv = repo / ".bench-venv-pr"
  removeDir(baseVenv)
  removeDir(prVenv)
  banner("Creating isolated venvs ...")
  createVenv(baseVenv, pixiPython)
  createVenv(prVenv, pixiPython)

  let basePython = venvPython(baseVenv)
  let prPython = venvPython(prVenv)

  # Install bench deps into both venvs (ASV, spyglass, pypotlib)
  banner("Installing benchmark dependencies ...")
  const spyglass = "git+https://github.com/airspeed-velocity/asv_spyglass.git@cleanerDesign"
  discard runOrDie(&"uv pip install --python {basePython} pypotlib asv \"{spyglass}\"")
  discard runOrDie(&"uv pip install --python {prPython} pypotlib asv \"{spyglass}\"")
  discard run("asv machine --yes")

  # Wipe stale ASV results to avoid picking up old files during comparison.
  # Skip when --keep-venvs is set so the user can inspect previous results.
  if not keepVenvs:
    let resultsDir = repo / AsvResultsDir
    if dirExists(resultsDir):
      removeDir(resultsDir)

  # Create a worktree for the base branch
  let worktreeDir = repo / ".bench-worktree"
  removeWorktree(worktreeDir)
  createWorktree(worktreeDir, baseSha)

  # Copy the PR's benchmark suite + config into the worktree so both
  # runs use the same benchmark code.
  let destBench = worktreeDir / "benchmarks"
  removeDir(destBench)
  copyDir(repo / "benchmarks", destBench)
  copyFile(repo / "asv.conf.json", worktreeDir / "asv.conf.json")

  try:
    let t0 = cpuTime()

    # -- Phase 1: build both branches in parallel --------------------------
    banner("Building both branches in parallel ...")

    var baseBuildProc = startProcess(
      "/bin/bash", args = ["-c",
        &"""cd {worktreeDir} && \
           rm -rf build/cp* && \
           uv pip install --python {basePython} -e . 2>&1"""],
      options = {poUsePath, poStdErrToStdOut}
    )

    var prBuildProc = startProcess(
      "/bin/bash", args = ["-c",
        &"""cd {repo} && \
           rm -rf build/cp* && \
           uv pip install --python {prPython} -e . 2>&1"""],
      options = {poUsePath, poStdErrToStdOut}
    )

    let baseBuildOut = baseBuildProc.outputStream.readAll()
    let baseBuildCode = baseBuildProc.waitForExit()
    baseBuildProc.close()

    let prBuildOut = prBuildProc.outputStream.readAll()
    let prBuildCode = prBuildProc.waitForExit()
    prBuildProc.close()

    if baseBuildCode != 0:
      stderr.writeLine &"\nBase branch build failed:\n{baseBuildOut}"
      quit 1
    if prBuildCode != 0:
      stderr.writeLine &"\nPR branch build failed:\n{prBuildOut}"
      quit 1

    # -- Phase 2: benchmark sequentially (no CPU contention) ---------------
    banner(&"Benchmarking {baseBranch} ...")
    let (baseOutput, baseCode) = run(
      &"""cd {worktreeDir} && \
         {basePython} -m asv run -E "existing:{basePython}" \
           --set-commit-hash {baseSha} \
           --record-samples --quick 2>&1""")

    banner(&"Benchmarking {prRef} ...")
    let (prOutput, prCode) = run(
      &"""cd {repo} && \
         {prPython} -m asv run -E "existing:{prPython}" \
           --set-commit-hash {prSha} \
           --record-samples --quick 2>&1""")

    let elapsed = cpuTime() - t0

    echo ""
    banner(&"{baseBranch} results:")
    for line in baseOutput.splitLines:
      if line.contains("···") or (line.startsWith("[") and line.contains("%")):
        echo "  ", line

    echo ""
    banner(&"{prRef} results:")
    for line in prOutput.splitLines:
      if line.contains("···") or (line.startsWith("[") and line.contains("%")):
        echo "  ", line

    if baseCode != 0:
      stderr.writeLine &"\nBase branch bench failed:\n{baseOutput}"
      quit 1
    if prCode != 0:
      stderr.writeLine &"\nPR branch bench failed:\n{prOutput}"
      quit 1

    # Copy base branch ASV results into the main repo's .asv/results
    let worktreeResults = worktreeDir / AsvResultsDir
    if dirExists(worktreeResults):
      for kind, path in walkDir(worktreeResults):
        let dest = repo / AsvResultsDir / path.lastPathPart
        if kind == pcDir:
          createDir(dest)
          for _, f in walkDir(path):
            copyFile(f, dest / f.lastPathPart)
        elif kind == pcFile:
          copyFile(path, dest)

    # Compare
    echo ""
    banner("Comparing results ...")

    var machine = ""
    for kind, path in walkDir(repo / AsvResultsDir):
      if kind == pcDir and path.lastPathPart != "benchmarks.json":
        machine = path.lastPathPart
        break

    if machine.len == 0:
      stderr.writeLine "No machine directory found in .asv/results/"
      quit 1

    let machineDir = repo / AsvResultsDir / machine
    var beforeFile, afterFile = ""
    for kind, path in walkDir(machineDir):
      if kind == pcFile:
        let name = path.lastPathPart
        # Match on both commit prefix AND venv pattern to avoid stale results
        if name.startsWith(baseSha[0..7]) and "bench-venv-base" in name:
          beforeFile = path
        elif name.startsWith(prSha[0..7]) and "bench-venv-pr" in name:
          afterFile = path

    if beforeFile.len == 0 or afterFile.len == 0:
      stderr.writeLine &"Missing result files (before={beforeFile}, after={afterFile})"
      quit 1

    echo &"  before ({baseBranch}): {beforeFile.lastPathPart}"
    echo &"  after  ({prRef}): {afterFile.lastPathPart}"

    let benchJson = repo / AsvResultsDir / "benchmarks.json"
    let (cmpOut, cmpCode) = run(
      &"""asv-spyglass compare --sort ratio --no-env-label """ &
      &"""--label-before "{baseBranch}" --label-after "{prRef}" """ &
      &""""{beforeFile}" "{afterFile}" "{benchJson}" """)
    if cmpCode != 0:
      stderr.writeLine &"asv-spyglass compare failed:\n{cmpOut}"
    echo ""
    echo cleanSpyglassOutput(cmpOut)

    echo &"\nCompleted in {elapsed:.1f}s. Results in {AsvResultsDir}/"

  finally:
    removeWorktree(worktreeDir)
    if not keepVenvs:
      banner("Cleaning up venvs ...")
      removeDir(baseVenv)
      removeDir(prVenv)
    else:
      echo &"Kept venvs at {baseVenv} and {prVenv}"

when isMainModule:
  main()
