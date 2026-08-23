let meta = #{
    name: "eon-4prf-relax-abi",
    description: "12-specialist SOTA C ABI for libeon_relax_engine.so; dlpk + rgpot engine mirror",
    when_to_use: "Design eOn-4prf create/run/destroy waist before or during dest implementation",
    phases: [
        #{ title: "Design", detail: "twelve independent C-ABI specialists" },
        #{ title: "Synthesize", detail: "one synthesizer writes the dest waist spec" },
    ],
};

let design_schema = #{
    "type": "object",
    "required": ["surface", "versioning", "reject", "evidence"],
    "properties": #{
        "surface": #{ "type": "string" },
        "versioning": #{ "type": "string" },
        "reject": #{ "type": "string" },
        "evidence": #{ "type": "string" },
    },
};

let synth_schema = #{
    "type": "object",
    "required": ["ok", "spec", "key_decisions"],
    "properties": #{
        "ok": #{ "type": "boolean" },
        "spec": #{ "type": "string" },
        "key_decisions": #{ "type": "string" },
    },
};

fn constraints() {
    let s = "";
    s += "HARD CONSTRAINTS:\n";
    s += "- Dest checkout: /home/rgoswami/Git/Github/TheochemUI/eOn (HaoZeke origin).\n";
    s += "- Ticket eOn-4prf: dlopen plugin libeon_relax_engine.so exporting eon_relax_create, eon_relax_run, eon_relax_destroy.\n";
    s += "- Mirror include/eon/potentials/Rgpot/engine_c_abi.h, direction reversed (eOn is the engine, host supplies the surface).\n";
    s += "- Config is capnp NebParams / SaddleParams from schema/eon_params.capnp SSOT. Do not invent a second param language.\n";
    s += "- Surface callback evaluates the whole band per iteration (batch, image index per system).\n";
    s += "- NudgedElasticBand and MinModeSaddleSearch/ImprovedDimer run unchanged behind the waist.\n";
    s += "- NEBStatus::MAX_UNCERTAINTY / gp_surrogate uncertainty must appear in the outcome status.\n";
    s += "- Matter energy cache must key on a surface epoch, not positions alone.\n";
    s += "- Deterministic given (seed, epoch); version hash reported for run records.\n";
    s += "- C ABI inspiration is dlpk/DLPack, then engine_c_abi.h, then PETSc/TAO, GSL:\n";
    s += "  * Closed C enums with explicit integer values.\n";
    s += "  * Version stamp: major = layout break, minor = new enum values / additive symbols.\n";
    s += "  * Unknown enumerant is fail-closed, not a silent fallback.\n";
    s += "  * NULL config selects documented Parameters NSDMI defaults.\n";
    s += "  * Caller-owned buffers. No C++ in the public header. Three-valued int returns like rgpot_engine_force.\n";
    s += "  * Capability discovery by symbol presence (dlsym), same as engine_c_abi.h optional set.\n";
    s += "- Do not cargo/meson/cmake locally. Design only; do not edit files.\n";
    s += "- Do not flip gpr_optim production. This is dest eOn only.\n";
    s
}

let lenses = [
    #{
        label: "dlpk-versioning",
        brief: "You are the dlpk/DLPack C ABI specialist. Read /home/rgoswami/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/dlpk-0.3.0/src/sys.rs if present (DLPackVersion, DLDeviceType). Propose major/minor/layout for eon_relax_* so a host can refuse a layout break without reading other fields. Quote the dlpk major-vs-minor rule in evidence.",
    },
    #{
        label: "rgpot-mirror",
        brief: "You are the rgpot engine ABI specialist. Read /home/rgoswami/Git/Github/TheochemUI/eOn/include/eon/potentials/Rgpot/engine_c_abi.h in full. Propose eon_relax_create/run/destroy as the reverse of rgpot_engine_create/force_batch/destroy. Cite file:line. Reject any extra string-keyed channel.",
    },
    #{
        label: "capnp-ssot",
        brief: "You are the eOn params SSOT specialist. Read schema/eon_params.capnp and include/eon/Parameters.h neb_options_t plus gp_surrogate_options. Propose NebParams / SaddleParams / RelaxEngineParams field graph. Wire ordinals are API. Reject inventing INI strings in the C waist.",
    },
    #{
        label: "neb-status",
        brief: "You are the NEB status specialist. Read include/eon/NudgedElasticBand.h NEBStatus, client/NEBObjectiveFunction.cpp isUncertain, client/NudgedElasticBand.cpp compute MAX_UNCERTAINTY. Propose a closed eon_relax_status_t that maps GOOD / BAD_MAX_ITERATIONS / MAX_UNCERTAINTY fail-closed. Unknown C status is invalid.",
    },
    #{
        label: "matter-epoch",
        brief: "You are the Matter cache specialist. Read include/eon/Matter.h and client/Matter.cpp computePotential. Propose how surface epoch enters the cache key so a GP refit at identical positions cannot return a stale energy. Cite the current recomputePotential boolean as the defect.",
    },
    #{
        label: "batch-surface",
        brief: "You are the band-batch specialist. Read client/NudgedElasticBand.cpp updateForces forceBatch path and Potential::forceBatch. Propose the C surface callback layout (strided positions/forces, image index per system, optional variances). Reject N separate force() symbols as the only path.",
    },
    #{
        label: "saddle-kind",
        brief: "You are the saddle/dimer specialist. Read include/eon/MinModeSaddleSearch.h and include/eon/ImprovedDimer.h if present. Propose how kind=saddle is selected (capnp arm vs closed enum field) and how the initial mode buffer is passed. Unknown kind is fail-closed.",
    },
    #{
        label: "petsc-tao",
        brief: "You are the PETSc/TAO C API specialist. Recall TaoSetFromOptions / SNES function callbacks: the solver owns the loop, the host owns the residual. Propose run() so eOn owns NEB/dimer iterations and the host only supplies the surface, matching that split.",
    },
    #{
        label: "gsl-nlopt",
        brief: "You are the GSL + NLopt C API specialist. Argue whether eon_relax_run stays ONE entry with a kind field, or grows eon_relax_run_neb / eon_relax_run_saddle. Recommend one and reject the other. Cite how GSL uses one gsl_multimin_fdfminimizer_set vs many types.",
    },
    #{
        label: "version-hash",
        brief: "You are the reproducibility specialist. Read client/meson.build version.h.in GIT_HASH. Propose eon_relax_version_hash() so a run record can pin dest identity. Deterministic given (seed, epoch).",
    },
    #{
        label: "fail-closed",
        brief: "You are the fail-closed ABI specialist. List every invalid input (NULL engine, NULL band, n_images<2 for NEB, unknown kind, unknown status, capnp with wrong root, surface returning fatal) and the exact negative code. Silent success is a reject.",
    },
    #{
        label: "consumer-gpr",
        brief: "You are the gpr_optim consumer specialist. Read gpr_optim-d8k2 and gpr/neb/BandRelaxationEngine.h plus gpr/neb/DestLbfgsEngine.h if present under /home/rgoswami/Git/Github/TheochemUI/gpr_optim. Propose the smallest C surface that EonNebEngine can wrap later. Do not implement the consume. Production gpNEB stays InternalLbfgsEngine.",
    },
];

phase("Design");
let jobs = [];
let i = 0;
while i < lenses.len() {
    let p = "";
    p += constraints();
    p += "\nROLE: ";
    p += lenses[i].brief;
    p += "\nRead the named files with read_file/grep before answering. Empty evidence is invalid.\n";
    p += "Return surface (the C symbols/structs/enums you want), versioning (major/minor/layout rule), reject (what you refuse), evidence (file:line quotes).\n";
    jobs.push(#{
        prompt: p,
        label: lenses[i].label,
        capability_mode: "read-only",
        output_schema: design_schema,
    });
    i += 1;
}
let designs = parallel(jobs);

phase("Synthesize");
let blob = "";
let k = 0;
while k < designs.len() {
    if designs[k] != () && designs[k].success && designs[k].output.surface != () {
        blob += "## ";
        blob += lenses[k].label;
        blob += "\n";
        blob += designs[k].output.surface;
        blob += "\nversioning: ";
        blob += designs[k].output.versioning;
        blob += "\nreject: ";
        blob += designs[k].output.reject;
        blob += "\nevidence: ";
        blob += designs[k].output.evidence;
        blob += "\n\n";
    }
    k += 1;
}
let sp = "";
sp += constraints();
sp += "\nYou are the synthesizer. Merge the twelve specialist reports into ONE dest C waist spec for eOn-4prf.\n";
sp += "The spec must name every public symbol, every enum value, the NULL-config default, the fail-closed table, and the Matter epoch cache rule.\n";
sp += "Do not edit files. Do not implement. Return ok=true only if all twelve reports were usable.\n";
sp += "REPORTS:\n";
sp += blob;
let synth = agent(sp, #{
    label: "synth-4prf",
    capability_mode: "read-only",
    output_schema: synth_schema,
});
let ok = synth != () && synth.success && synth.output.ok == true;
let spec = "";
let dec = "";
if synth != () && synth.success {
    if synth.output.spec != () { spec = synth.output.spec; }
    if synth.output.key_decisions != () { dec = synth.output.key_decisions; }
}
let rpt = "# eOn-4prf relax ABI\n\n";
rpt += spec;
rpt += "\n\n## decisions\n";
rpt += dec;
let pth = write_scratch_file("eon-4prf-abi.md", rpt);
complete(#{ path: pth, ok: ok, specialists: designs.len() });
