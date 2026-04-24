---- MODULE scg_curvature_mode ----
EXTENDS Naturals, Sequences, TLC

\* Narrow state-machine model for SCG curvature-mode policy:
\* - missing config defaults to exact
\* - finite_difference is only requested by explicit opt-in
\* - invalid values fail fast
\* - exact may fall back to finite_difference only when the oracle is unsupported

VARIABLES
    \* @type: Str;
    phase,
    \* @type: Str;
    configMode,
    \* @type: Str;
    requestedMode,
    \* @type: Str;
    effectiveMode,
    \* @type: Bool;
    kernelSupportsExact,
    \* @type: Str;
    status

ConfigModes == {"missing", "exact", "finite_difference", "invalid"}
RequestedModes == {"unset", "exact", "finite_difference"}
EffectiveModes == {"unset", "exact", "finite_difference"}
Phases == {"parse", "select", "done"}
Statuses == {"ok", "error"}

vars == <<phase, configMode, requestedMode, effectiveMode, kernelSupportsExact, status>>

Init ==
    /\ phase = "parse"
    /\ configMode \in ConfigModes
    /\ requestedMode = "unset"
    /\ effectiveMode = "unset"
    /\ kernelSupportsExact \in BOOLEAN
    /\ status = "ok"

ParseMissing ==
    /\ phase = "parse"
    /\ configMode = "missing"
    /\ phase' = "select"
    /\ requestedMode' = "exact"
    /\ UNCHANGED <<configMode, effectiveMode, kernelSupportsExact, status>>

ParseExact ==
    /\ phase = "parse"
    /\ configMode = "exact"
    /\ phase' = "select"
    /\ requestedMode' = "exact"
    /\ UNCHANGED <<configMode, effectiveMode, kernelSupportsExact, status>>

ParseFiniteDifference ==
    /\ phase = "parse"
    /\ configMode = "finite_difference"
    /\ phase' = "select"
    /\ requestedMode' = "finite_difference"
    /\ UNCHANGED <<configMode, effectiveMode, kernelSupportsExact, status>>

ParseInvalid ==
    /\ phase = "parse"
    /\ configMode = "invalid"
    /\ phase' = "done"
    /\ status' = "error"
    /\ UNCHANGED <<configMode, requestedMode, effectiveMode, kernelSupportsExact>>

SelectExact ==
    /\ phase = "select"
    /\ requestedMode = "exact"
    /\ kernelSupportsExact
    /\ phase' = "done"
    /\ effectiveMode' = "exact"
    /\ UNCHANGED <<configMode, requestedMode, kernelSupportsExact, status>>

SelectFallback ==
    /\ phase = "select"
    /\ requestedMode = "exact"
    /\ ~kernelSupportsExact
    /\ phase' = "done"
    /\ effectiveMode' = "finite_difference"
    /\ UNCHANGED <<configMode, requestedMode, kernelSupportsExact, status>>

SelectFiniteDifference ==
    /\ phase = "select"
    /\ requestedMode = "finite_difference"
    /\ phase' = "done"
    /\ effectiveMode' = "finite_difference"
    /\ UNCHANGED <<configMode, requestedMode, kernelSupportsExact, status>>

Next ==
    \/ ParseMissing
    \/ ParseExact
    \/ ParseFiniteDifference
    \/ ParseInvalid
    \/ SelectExact
    \/ SelectFallback
    \/ SelectFiniteDifference

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* Safety properties
UnknownModeErrors ==
    configMode /= "invalid" \/ status = "error" \/ phase = "parse"

MissingDefaultsToExact ==
    ~(configMode = "missing" /\ phase \in {"select", "done"}) \/ requestedMode = "exact"

ExplicitFiniteDifferenceRequest ==
    requestedMode /= "finite_difference" \/ configMode = "finite_difference"

FallbackOnlyWhenUnsupported ==
    ~((effectiveMode = "finite_difference" /\ requestedMode = "exact")) \/ ~kernelSupportsExact

ExactWhenSupported ==
    ~((requestedMode = "exact" /\ kernelSupportsExact /\ phase = "done" /\ status = "ok"))
        \/ effectiveMode = "exact"

Termination ==
    <>(phase = "done")

=============================================================================
