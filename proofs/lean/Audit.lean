import GprOptim
import Lean.Util.CollectAxioms

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let mut checked := 0
  for (name, info) in env.constants.toList do
    if let .thmInfo _ := info then
      if let some index := env.getModuleIdxFor? name then
        let sourceModule := env.allImportedModuleNames[index.toNat]!
        if sourceModule.toString.startsWith "GprOptim." then
          let axioms ← collectAxioms name
          for foundation in axioms do
            unless foundation == `propext || foundation == `Classical.choice ||
                foundation == `Quot.sound do
              throwError m!"{name} depends on unsupported axiom {foundation}"
          logInfo m!"{name}: {axioms}"
          checked := checked + 1
  if checked == 0 then
    throwError "No GprOptim theorems were audited"
  logInfo m!"Audited {checked} GprOptim theorems"
