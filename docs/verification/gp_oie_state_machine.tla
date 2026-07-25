---- MODULE gp_oie_state_machine ----
EXTENDS Naturals, FiniteSets, TLC

\* TLA+ model for the GP-OIE NEB controller, including the MPI contract.
\*
\* Geometry is abstracted to a finite accepted-band level.  A certified
\* surrogate step increases the accepted level.  A rejected surrogate trial
\* creates an acquisition candidate and latches evalNextI, but the accepted
\* level remains the pre-trial level.
\*
\* MPI is modeled as an SPMD control plane plus domain-decomposed work:
\* every rank reaches the same phase and sees the same reduced control data
\* after collectives, while each oracle work slot has exactly one owner rank.

CONSTANTS
    \* @type: Int;
    MaxBand,
    \* @type: Int;
    MaxInner,
    \* @type: Int;
    MaxOracle,
    \* @type: Int;
    NumRanks

ASSUME MaxBand > 0 /\ MaxInner > 0 /\ MaxOracle > 0 /\ NumRanks > 0

VARIABLES
    \* @type: Str;
    phase,
    \* @type: Int;
    accepted,
    \* @type: Int;
    trial,
    \* @type: Int;
    preTrialAccepted,
    \* @type: Int;
    acceptedAtTarget,
    \* @type: Bool;
    evalNextI,
    \* @type: Bool;
    evalNextCI,
    \* @type: Bool;
    selectedHadFailed,
    \* @type: Bool;
    selectedHadCI,
    \* @type: Str;
    target,
    \* @type: Int;
    training,
    \* @type: Int;
    inner,
    \* @type: Str;
    stopReason,
    \* @type: Str;
    status,
    \* @type: Int -> Str;
    rankPhase,
    \* @type: Int -> Int;
    rankAccepted,
    \* @type: Int -> Int;
    rankTraining,
    \* @type: Int -> Set(Int);
    ownedOracleSlots

Bands == 0..MaxBand
NoBand == MaxBand + 1
TrialValues == 0..NoBand
Ranks == 1..NumRanks

Phases == {"select", "oracle", "append", "predict", "relax", "check", "done"}
Targets == {"none", "failed", "ci", "variance"}
StopReasons == {"none", "surrogateConverged", "trustRejected",
                "varianceRejected", "stepBudget", "numericalFailure"}
RejectReasons == {"trustRejected", "varianceRejected"}
Statuses == {"running", "converged", "failed"}

vars == <<phase, accepted, trial, preTrialAccepted, acceptedAtTarget,
          evalNextI, evalNextCI, selectedHadFailed, selectedHadCI, target,
          training, inner, stopReason, status, rankPhase, rankAccepted,
          rankTraining, ownedOracleSlots>>

TypeOK ==
    /\ phase \in Phases
    /\ accepted \in Bands
    /\ trial \in TrialValues
    /\ preTrialAccepted \in Bands
    /\ acceptedAtTarget \in Bands
    /\ evalNextI \in BOOLEAN
    /\ evalNextCI \in BOOLEAN
    /\ selectedHadFailed \in BOOLEAN
    /\ selectedHadCI \in BOOLEAN
    /\ target \in Targets
    /\ training \in 0..MaxOracle
    /\ inner \in 0..MaxInner
    /\ stopReason \in StopReasons
    /\ status \in Statuses
    /\ rankPhase \in [Ranks -> Phases]
    /\ rankAccepted \in [Ranks -> Bands]
    /\ rankTraining \in [Ranks -> 0..MaxOracle]
    /\ ownedOracleSlots \in [Ranks -> SUBSET (1..MaxOracle)]

SyncRankViews(nextPhase, nextAccepted, nextTraining) ==
    /\ rankPhase' = [r \in Ranks |-> nextPhase]
    /\ rankAccepted' = [r \in Ranks |-> nextAccepted]
    /\ rankTraining' = [r \in Ranks |-> nextTraining]

Init ==
    /\ phase = "select"
    /\ accepted = 0
    /\ trial = NoBand
    /\ preTrialAccepted = 0
    /\ acceptedAtTarget = 0
    /\ evalNextI = FALSE
    /\ evalNextCI = FALSE
    /\ selectedHadFailed = FALSE
    /\ selectedHadCI = FALSE
    /\ target = "none"
    /\ training = 0
    /\ inner = 0
    /\ stopReason = "none"
    /\ status = "running"
    /\ rankPhase = [r \in Ranks |-> "select"]
    /\ rankAccepted = [r \in Ranks |-> 0]
    /\ rankTraining = [r \in Ranks |-> 0]
    /\ ownedOracleSlots = [r \in Ranks |-> {}]

SelectFailed ==
    /\ phase = "select"
    /\ evalNextI
    /\ phase' = "oracle"
    /\ target' = "failed"
    /\ selectedHadFailed' = TRUE
    /\ selectedHadCI' = evalNextCI
    /\ acceptedAtTarget' = accepted
    /\ evalNextI' = FALSE
    /\ SyncRankViews("oracle", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, evalNextCI,
                  training, inner, stopReason, status, ownedOracleSlots>>

SelectCI ==
    /\ phase = "select"
    /\ ~evalNextI
    /\ evalNextCI
    /\ phase' = "oracle"
    /\ target' = "ci"
    /\ selectedHadFailed' = FALSE
    /\ selectedHadCI' = TRUE
    /\ acceptedAtTarget' = accepted
    /\ evalNextCI' = FALSE
    /\ SyncRankViews("oracle", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, evalNextI,
                  training, inner, stopReason, status, ownedOracleSlots>>

SelectVariance ==
    /\ phase = "select"
    /\ ~evalNextI
    /\ ~evalNextCI
    /\ phase' = "oracle"
    /\ target' = "variance"
    /\ selectedHadFailed' = FALSE
    /\ selectedHadCI' = FALSE
    /\ acceptedAtTarget' = accepted
    /\ SyncRankViews("oracle", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, evalNextI, evalNextCI,
                  training, inner, stopReason, status, ownedOracleSlots>>

OracleEval ==
    /\ phase = "oracle"
    /\ training < MaxOracle
    /\ \E owner \in Ranks :
        /\ phase' = "append"
        /\ training' = training + 1
        /\ ownedOracleSlots' =
            [ownedOracleSlots EXCEPT ![owner] = @ \cup {training + 1}]
        /\ SyncRankViews("append", accepted, training + 1)
        /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                      evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                      target, inner, stopReason, status>>

AppendTraining ==
    /\ phase = "append"
    /\ phase' = "predict"
    /\ SyncRankViews("predict", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, stopReason, status,
                  ownedOracleSlots>>

PredictAcceptedBand ==
    /\ phase = "predict"
    /\ phase' = "relax"
    /\ inner' = 0
    /\ stopReason' = "none"
    /\ trial' = NoBand
    /\ preTrialAccepted' = accepted
    /\ SyncRankViews("relax", accepted, training)
    /\ UNCHANGED <<accepted, acceptedAtTarget, evalNextI, evalNextCI,
                  selectedHadFailed, selectedHadCI, target, training, status,
                  ownedOracleSlots>>

CommitCertifiedStep ==
    /\ phase = "relax"
    /\ inner < MaxInner
    /\ accepted < MaxBand
    /\ accepted' = accepted + 1
    /\ preTrialAccepted' = accepted + 1
    /\ trial' = NoBand
    /\ inner' = inner + 1
    /\ SyncRankViews("relax", accepted + 1, training)
    /\ UNCHANGED <<phase, acceptedAtTarget, evalNextI, evalNextCI,
                  selectedHadFailed, selectedHadCI, target, training,
                  stopReason, status, ownedOracleSlots>>

RejectTrustStep ==
    /\ phase = "relax"
    /\ inner < MaxInner
    /\ accepted < MaxBand
    /\ phase' = "check"
    /\ trial' = accepted + 1
    /\ preTrialAccepted' = accepted
    /\ stopReason' = "trustRejected"
    /\ evalNextI' = TRUE
    /\ SyncRankViews("check", accepted, training)
    /\ UNCHANGED <<accepted, acceptedAtTarget, evalNextCI, selectedHadFailed,
                  selectedHadCI, target, training, inner, status,
                  ownedOracleSlots>>

RejectVarianceStep ==
    /\ phase = "relax"
    /\ inner < MaxInner
    /\ accepted < MaxBand
    /\ phase' = "check"
    /\ trial' = accepted + 1
    /\ preTrialAccepted' = accepted
    /\ stopReason' = "varianceRejected"
    /\ evalNextI' = TRUE
    /\ SyncRankViews("check", accepted, training)
    /\ UNCHANGED <<accepted, acceptedAtTarget, evalNextCI, selectedHadFailed,
                  selectedHadCI, target, training, inner, status,
                  ownedOracleSlots>>

SurrogateConverged ==
    /\ phase = "relax"
    /\ accepted = MaxBand
    /\ phase' = "check"
    /\ trial' = NoBand
    /\ stopReason' = "surrogateConverged"
    /\ SyncRankViews("check", accepted, training)
    /\ UNCHANGED <<accepted, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, status, ownedOracleSlots>>

StepBudgetReached ==
    /\ phase = "relax"
    /\ inner = MaxInner
    /\ phase' = "check"
    /\ trial' = NoBand
    /\ stopReason' = "stepBudget"
    /\ SyncRankViews("check", accepted, training)
    /\ UNCHANGED <<accepted, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, status, ownedOracleSlots>>

NumericalFailure ==
    /\ phase = "relax"
    /\ phase' = "check"
    /\ trial' = NoBand
    /\ stopReason' = "numericalFailure"
    /\ SyncRankViews("check", accepted, training)
    /\ UNCHANGED <<accepted, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, status, ownedOracleSlots>>

CheckConverged ==
    /\ phase = "check"
    /\ accepted = MaxBand
    /\ phase' = "done"
    /\ status' = "converged"
    /\ SyncRankViews("done", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, stopReason, ownedOracleSlots>>

CheckNumericalFailure ==
    /\ phase = "check"
    /\ stopReason = "numericalFailure"
    /\ accepted < MaxBand
    /\ phase' = "done"
    /\ status' = "failed"
    /\ SyncRankViews("done", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, stopReason, ownedOracleSlots>>

CheckOracleBudget ==
    /\ phase = "check"
    /\ stopReason /= "numericalFailure"
    /\ accepted < MaxBand
    /\ training >= MaxOracle
    /\ phase' = "done"
    /\ status' = "failed"
    /\ SyncRankViews("done", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                  evalNextI, evalNextCI, selectedHadFailed, selectedHadCI,
                  target, training, inner, stopReason, ownedOracleSlots>>

CheckContinue ==
    /\ phase = "check"
    /\ stopReason /= "numericalFailure"
    /\ accepted < MaxBand
    /\ training < MaxOracle
    /\ phase' = "select"
    /\ target' = "none"
    /\ selectedHadFailed' = FALSE
    /\ selectedHadCI' = FALSE
    /\ stopReason' = "none"
    /\ evalNextCI' \in BOOLEAN
    /\ SyncRankViews("select", accepted, training)
    /\ UNCHANGED <<accepted, trial, preTrialAccepted, acceptedAtTarget,
                  evalNextI, training, inner, status, ownedOracleSlots>>

Next ==
    \/ SelectFailed
    \/ SelectCI
    \/ SelectVariance
    \/ OracleEval
    \/ AppendTraining
    \/ PredictAcceptedBand
    \/ CommitCertifiedStep
    \/ RejectTrustStep
    \/ RejectVarianceStep
    \/ SurrogateConverged
    \/ StepBudgetReached
    \/ NumericalFailure
    \/ CheckConverged
    \/ CheckNumericalFailure
    \/ CheckOracleBudget
    \/ CheckContinue

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* Failed-step targets dominate CI targets and variance acquisition.
TargetPriority ==
    phase \in {"oracle", "append", "predict"} =>
        /\ (selectedHadFailed => target = "failed")
        /\ (~selectedHadFailed /\ selectedHadCI => target = "ci")
        /\ (~selectedHadFailed /\ ~selectedHadCI => target = "variance")

\* Oracle evaluation and GP refit phases do not mutate the accepted band.
OracleDoesNotMutateAccepted ==
    phase \in {"oracle", "append", "predict"} => accepted = acceptedAtTarget

\* A rejected surrogate trial rolls back to the pre-trial accepted band.
RejectedTrialRollback ==
    ~(phase = "check" /\ stopReason \in RejectReasons)
        \/ (accepted = preTrialAccepted /\ trial /= NoBand /\ accepted /= trial)

\* Convergence is certified only from the accepted band, never from a trial.
ConvergenceUsesAcceptedBand ==
    status /= "converged" \/ accepted = MaxBand

\* Rejection does not certify final convergence.
RejectedTrialDoesNotConverge ==
    ~(status = "converged" /\ stopReason \in RejectReasons)

\* Every MPI rank follows the same synchronized control phase.
SynchronizedControlState ==
    \A r \in Ranks : rankPhase[r] = phase

\* Every MPI rank sees the same accepted-band metadata after collectives.
SynchronizedAcceptedBand ==
    \A r \in Ranks : rankAccepted[r] = accepted

\* Every MPI rank sees the same oracle-training count after collectives.
SynchronizedTrainingState ==
    \A r \in Ranks : rankTraining[r] = training

\* Oracle work is decomposed: no evaluated slot is owned by two ranks.
OracleWorkPartitioned ==
    \A r1, r2 \in Ranks : r1 /= r2 =>
        ownedOracleSlots[r1] \cap ownedOracleSlots[r2] = {}

\* All completed oracle slots have exactly one owner.
OracleWorkComplete ==
    \A slot \in 1..MaxOracle :
        (slot <= training) <=> (slot \in UNION {ownedOracleSlots[r] : r \in Ranks})

Termination ==
    <>(phase = "done")

=============================================================================
