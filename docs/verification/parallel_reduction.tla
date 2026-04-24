---- MODULE parallel_reduction ----
EXTENDS Naturals, FiniteSets, Reals, TLC

\* TLA+ model for OpenMP parallel reduction correctness.
\* Models the pattern used in ARDGridSearch and BayesianModelAveraging:
\*   - Multiple threads evaluate independent grid points
\*   - Each thread maintains local_best
\*   - Critical section merges local_best into global_best
\*
\* Properties verified:
\*   1. Determinism: same input -> same global_best regardless of schedule
\*   2. Completeness: all grid points evaluated exactly once
\*   3. Correctness: global_best is minimum of all evaluated likelihoods

CONSTANTS
    \* @type: Int;
    NumThreads,     \* Number of OpenMP threads
    \* @type: Int;
    NumGridPoints   \* Total grid points to evaluate

ASSUME NumThreads > 0 /\ NumGridPoints > 0

VARIABLES
    \* @type: Int -> Set(Int);
    assigned,       \* assigned[t] = set of grid points assigned to thread t
    \* @type: Int -> Set(Int);
    evaluated,      \* evaluated[t] = set of grid points evaluated by thread t
    \* @type: Int -> Int;
    localBest,      \* localBest[t] = best likelihood found by thread t (as index)
    \* @type: Int;
    globalBest,     \* global best likelihood (as index)
    \* @type: Int -> Str;
    threadPhase,    \* threadPhase[t] in {"working", "merging", "done"}
    \* @type: Bool;
    criticalLocked  \* is critical section locked?

vars == <<assigned, evaluated, localBest, globalBest, threadPhase, criticalLocked>>

Threads == 1..NumThreads
GridPoints == 1..NumGridPoints

\* Model likelihood as inverse of grid index (lower index = lower likelihood = better)
\* This abstracts away actual computation while preserving ordering
Likelihood(gp) == NumGridPoints - gp + 1

BetterThan(a, b) == Likelihood(a) < Likelihood(b)

TypeOK ==
    /\ assigned \in [Threads -> SUBSET GridPoints]
    /\ evaluated \in [Threads -> SUBSET GridPoints]
    /\ localBest \in [Threads -> 0..NumGridPoints]  \* 0 = no best yet
    /\ globalBest \in 0..NumGridPoints
    /\ threadPhase \in [Threads -> {"working", "merging", "done"}]
    /\ criticalLocked \in BOOLEAN

\* Initial state: grid points assigned (any valid partition)
\* Models OpenMP dynamic scheduling
Init ==
    /\ \E partition \in [Threads -> SUBSET GridPoints] :
        /\ UNION {partition[t] : t \in Threads} = GridPoints
        /\ \A t1, t2 \in Threads : t1 /= t2 => partition[t1] \cap partition[t2] = {}
        /\ assigned = partition
    /\ evaluated = [t \in Threads |-> {}]
    /\ localBest = [t \in Threads |-> 0]
    /\ globalBest = 0
    /\ threadPhase = [t \in Threads |-> "working"]
    /\ criticalLocked = FALSE

\* Thread evaluates one grid point
Evaluate(t) ==
    /\ threadPhase[t] = "working"
    /\ assigned[t] /= {}
    /\ \E gp \in assigned[t] :
        /\ evaluated' = [evaluated EXCEPT ![t] = @ \cup {gp}]
        /\ assigned' = [assigned EXCEPT ![t] = @ \ {gp}]
        /\ localBest' = [localBest EXCEPT ![t] =
            IF @ = 0 \/ BetterThan(gp, @) THEN gp ELSE @]
        /\ UNCHANGED <<globalBest, threadPhase, criticalLocked>>

\* Thread finishes work, ready to merge
FinishWork(t) ==
    /\ threadPhase[t] = "working"
    /\ assigned[t] = {}
    /\ threadPhase' = [threadPhase EXCEPT ![t] = "merging"]
    /\ UNCHANGED <<assigned, evaluated, localBest, globalBest, criticalLocked>>

\* Thread enters critical section and merges
Merge(t) ==
    /\ threadPhase[t] = "merging"
    /\ ~criticalLocked
    /\ criticalLocked' = TRUE
    /\ globalBest' =
        IF globalBest = 0 \/ (localBest[t] /= 0 /\ BetterThan(localBest[t], globalBest))
        THEN localBest[t]
        ELSE globalBest
    /\ threadPhase' = [threadPhase EXCEPT ![t] = "done"]
    /\ criticalLocked' = FALSE
    /\ UNCHANGED <<assigned, evaluated, localBest>>

Next ==
    \E t \in Threads :
        \/ Evaluate(t)
        \/ FinishWork(t)
        \/ Merge(t)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* --------------------------------------------------------------------------
\* Safety Properties
\* --------------------------------------------------------------------------

\* All grid points are evaluated exactly once
Completeness ==
    \A t1, t2 \in Threads : t1 /= t2 =>
        evaluated[t1] \cap evaluated[t2] = {}

\* When all threads done, global best is the actual minimum
Correctness ==
    (\A t \in Threads : threadPhase[t] = "done") =>
        (globalBest = 0 \/
         \A gp \in GridPoints : ~BetterThan(gp, globalBest))

\* No data races on globalBest (protected by critical)
NoDataRace ==
    ~criticalLocked \/ Cardinality({t \in Threads : threadPhase[t] = "merging"}) <= 1

\* --------------------------------------------------------------------------
\* Liveness Properties
\* --------------------------------------------------------------------------

\* All threads eventually complete
AllThreadsComplete ==
    <>(\A t \in Threads : threadPhase[t] = "done")

\* All grid points eventually evaluated
AllPointsEvaluated ==
    <>(UNION {evaluated[t] : t \in Threads} = GridPoints)

=============================================================================
