## bench_compare.nim — A/B benchmark comparison using git worktrees.
##
## Builds and benchmarks both the base branch and the current HEAD in
## parallel via separate worktrees, then compares with asv-spyglass.
##
## Usage:
##   pixi run -e python bench            # via pixi task
##   nim r scripts/bench_compare.nim      # directly
##   nim r scripts/bench_compare.nim main # explicit base branch

import std/[os, osproc, strutils, strformat, streams, terminal, times]

const AsvResultsDir = ".asv/results"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

proc run(cmd: string, workDir = ""): tuple[output: string, exitCode: int] =
  ## Run a shell command and return (output, exitCode).
  execCmdEx(cmd, workingDir = if workDir.len > 0: workDir else: getCurrentDir())

proc runOrDie(cmd: string, workDir = ""): string =
  ## Run a command; abort on failure.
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

# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

proc repoRoot(): string =
  runOrDie("git rev-parse --show-toplevel")

proc currentBranch(): string =
  runOrDie("git rev-parse --abbrev-ref HEAD")

proc resolveRev(rev: string): string =
  runOrDie(&"git rev-parse {rev}")

proc isDirty(): bool =
  let (_, c1) = run("git diff --quiet")
  let (_, c2) = run("git diff --cached --quiet")
  c1 != 0 or c2 != 0

# ---------------------------------------------------------------------------
# Worktree lifecycle
# ---------------------------------------------------------------------------

proc createWorktree(path, rev: string) =
  ## Create a detached worktree at `path` for `rev`.
  discard runOrDie(&"git worktree add --detach {path} {rev}")

proc removeWorktree(path: string) =
  discard run(&"git worktree remove --force {path}")
  removeDir(path)  # belt-and-suspenders

# ---------------------------------------------------------------------------
# Build + benchmark in a worktree (or the main repo)
# ---------------------------------------------------------------------------

proc buildAndBench(workDir, commitHash, python, label: string): int =
  ## Build Python bindings and run ASV in `workDir`. Returns exit code.
  banner(&"Building {label} ...")

  # Clear stale meson-python build cache
  for kind, path in walkDir(workDir / "build"):
    if kind == pcDir and path.lastPathPart.startsWith("cp"):
      removeDir(path)

  # Build
  let buildCmd = &"pixi run -e python -- pip install --no-build-isolation -e {workDir}"
  let (buildOut, buildCode) = run(buildCmd)
  if buildCode != 0:
    stderr.writeLine &"Build failed for {label}:\n{buildOut}"
    return buildCode

  # Copy the PR's benchmark suite into the worktree so both runs
  # use the same benchmark code.
  let repo = repoRoot()
  let destBench = workDir / "benchmarks"
  let destConf = workDir / "asv.conf.json"
  if workDir != repo:
    removeDir(destBench)
    copyDir(repo / "benchmarks", destBench)
    copyFile(repo / "asv.conf.json", destConf)

  banner(&"Benchmarking {label} ...")
  let asvCmd = &"asv run -E \"existing:{python}\" --set-commit-hash {commitHash} --record-samples --quick"
  let (asvOut, asvCode) = run(asvCmd, workDir = workDir)
  if asvCode != 0:
    stderr.writeLine &"ASV failed for {label}:\n{asvOut}"
    return asvCode

  # Print benchmark lines
  for line in asvOut.splitLines:
    if line.contains("···") or line.startsWith("["):
      echo line
  return 0

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

proc main() =
  let baseBranch = if paramCount() >= 1: paramStr(1) else: "main"
  let repo = repoRoot()
  setCurrentDir(repo)

  if isDirty():
    stderr.writeLine "ERROR: working tree is dirty — commit or stash first."
    quit 1

  let python = findExe("python")
  let prSha = resolveRev("HEAD")
  let prRef = currentBranch()
  let baseSha = resolveRev(baseBranch)

  echo &"""
=== Benchmark comparison ===
  base : {baseBranch} ({baseSha[0..11]})
  head : {prRef} ({prSha[0..11]})
  python: {python}
"""

  # Ensure deps are installed
  discard run("pip install -q pypotlib asv asv-spyglass")
  discard run("asv machine --yes")

  # Create a worktree for the base branch
  let worktreeDir = repo / ".bench-worktree"
  removeWorktree(worktreeDir)  # clean up from any prior run
  createWorktree(worktreeDir, baseSha)

  # The main repo stays on the PR branch — no checkout needed.
  # We need the pixi env visible from the worktree, so symlink .pixi.
  createSymlink(repo / ".pixi", worktreeDir / ".pixi")
  # Also need pixi.toml for `pixi run` to work in the worktree.
  copyFile(repo / "pixi.toml", worktreeDir / "pixi.toml")
  copyFile(repo / "pixi.lock", worktreeDir / "pixi.lock")

  try:
    # Build and benchmark in parallel
    let t0 = cpuTime()

    # Base branch in worktree (background)
    var baseProcess = startProcess(
      "/bin/bash", args = ["-c",
        &"""cd {worktreeDir} && rm -rf build/cp* && \
           pixi run -e python -- pip install --no-build-isolation -e . 2>&1 && \
           cp -r {repo}/benchmarks benchmarks 2>/dev/null; \
           cp {repo}/asv.conf.json asv.conf.json 2>/dev/null; \
           asv run -E "existing:{python}" \
             --set-commit-hash {baseSha} \
             --record-samples --quick 2>&1"""],
      options = {poUsePath, poStdErrToStdOut}
    )

    # PR branch in main repo (background)
    var prProcess = startProcess(
      "/bin/bash", args = ["-c",
        &"""cd {repo} && rm -rf build/cp* && \
           pixi run -e python -- pip install --no-build-isolation -e . 2>&1 && \
           asv run -E "existing:{python}" \
             --set-commit-hash {prSha} \
             --record-samples --quick 2>&1"""],
      options = {poUsePath, poStdErrToStdOut}
    )

    # Wait for both
    banner(&"Building & benchmarking both branches in parallel ...")

    let baseOutput = baseProcess.outputStream.readAll()
    let baseCode = baseProcess.waitForExit()
    baseProcess.close()

    let prOutput = prProcess.outputStream.readAll()
    let prCode = prProcess.waitForExit()
    prProcess.close()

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
      stderr.writeLine &"\nBase branch benchmark failed:\n{baseOutput}"
      quit 1
    if prCode != 0:
      stderr.writeLine &"\nPR branch benchmark failed:\n{prOutput}"
      quit 1

    # Copy base branch ASV results into the main repo's .asv/results
    let worktreeResults = worktreeDir / AsvResultsDir
    if dirExists(worktreeResults):
      for kind, path in walkDir(worktreeResults):
        let dest = repo / AsvResultsDir / path.lastPathPart
        if kind == pcDir:
          # Merge machine dirs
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
        if name.startsWith(baseSha[0..7]):
          beforeFile = path
        elif name.startsWith(prSha[0..7]):
          afterFile = path

    if beforeFile.len == 0 or afterFile.len == 0:
      stderr.writeLine &"Missing result files (before={beforeFile}, after={afterFile})"
      quit 1

    let benchJson = repo / AsvResultsDir / "benchmarks.json"
    let (cmpOut, cmpCode) = run(
      &"asv-spyglass compare \"{beforeFile}\" \"{afterFile}\" \"{benchJson}\"")
    echo ""
    echo cmpOut

    echo &"\nCompleted in {elapsed:.1f}s. Results in {AsvResultsDir}/"

  finally:
    removeWorktree(worktreeDir)

when isMainModule:
  main()
