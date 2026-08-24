let meta = #{
    name: "gpr-d8k2-barma-review",
    description: "12-agent BARMA review of gpr_optim-d8k2 dest eOn consume",
    when_to_use: "DestEonNebEngine exists; 12-voter consume review",
    phases: [
        #{ title: "Review-d8k2", detail: "twelve read-only votes; file every defect" },
    ],
};

let vote_schema = #{
    "type": "object",
    "required": ["accept", "evidence", "gaps"],
    "properties": #{
        "accept": #{ "type": "boolean" },
        "evidence": #{ "type": "string" },
        "gaps": #{ "type": "string" },
    },
};

let root = "/home/rgoswami/Git/Github/TheochemUI/gpr_optim";
if args != () && args.root != () { root = args.root; }

phase("Review-d8k2");
let jobs = [];
let n = 1;
while n <= 12 {
    let rp = "";
    rp += "You are BARMA voter " + n.to_string() + " of 12 for gpr_optim-d8k2.\n";
    rp += "Read-only. Checkout " + root + " on feat/activegp-predict-hotpath.\n";
    rp += "vault_issue_show gpr_optim-d8k2 and vault_issue_children gpr_optim-d8k2. Read those org bodies.\n";
    rp += "Grep and read_file gpr/neb/DestEonNebEngine.h gpr/neb/EonRelaxClient.h gpr/neb/EonRelaxClient.cpp gpr/neb/eon_relax_engine.h gpr/neb/GPNEB.cpp tests/gpr/neb/DestEonNebEngineTest.cpp tests/gpr/neb/EonRelaxClientTest.cpp dest /home/rgoswami/Git/Github/TheochemUI/eOn/include/eon/relax/eon_relax_engine.h.\n";
    rp += "File EVERY defect as a child of gpr_optim-d8k2 BEFORE you vote. This seat often cannot mint vissues; put every defect in gaps as TITLE :: file:line :: verify. Parent files children from gaps.\n";
    rp += "accept=true only with file:line evidence AND empty gaps AND no leftover nits.\n";
    rp += "ACCEPT only if ALL hold: (a) eon_relax_engine.h is ABI 2.1 matching dest, (b) EonRelaxClient dlsyms step/reset/set_epoch and refuses older stamps, (c) DestEonNebEngine is a BandRelaxationEngine over eon_relax_step, interiors packed, endpoints untouched, (d) GPNEB.cpp still constructs InternalLbfgsEngine, (e) dest step tests exist, (f) gprMeanSurfaceCallback reproduces a fitted GP at training geometries, (g) an acquisition-sequence parity test vs InternalLbfgsEngine exists. Open gpr_optim-b8pc is the production-swap ticket and does not block. Cite file:line.\n";
    rp += "Do not cargo/meson locally. Votes cite gpr_optim-d8k2 plus child ids or gap titles.\n";
    jobs.push(#{
        prompt: rp,
        label: "barma-d8k2-" + n.to_string(),
        capability_mode: "read-only",
        output_schema: vote_schema,
    });
    n += 1;
}
let votes = parallel(jobs);
let yes = 0;
let seen = 0;
let gaps = "";
for v in votes {
    if v != () && v.success && v.output.accept != () {
        seen += 1;
        let g = v.output.gaps;
        let clean = g == () || g == "";
        if v.output.accept == true && clean { yes += 1; }
        if !clean {
            gaps += g;
            gaps += "\n";
        }
    }
}
let committed = yes >= 7 && seen >= 12;
log("d8k2 barma " + yes.to_string() + "/" + seen.to_string());
let rpt = "# gpr-d8k2-barma-review\n\n";
rpt += "committed=" + committed.to_string() + " review=" + yes.to_string() + "/" + seen.to_string() + "\n";
rpt += gaps;
let pth = write_scratch_file("barma-d8k2.md", rpt);
complete(#{ path: pth, committed: committed, yes: yes, seen: seen });
