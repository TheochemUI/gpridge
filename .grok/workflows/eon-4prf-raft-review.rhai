let meta = #{
    name: "eon-4prf-raft-review",
    description: "Unanimous-clean 3-reviewer land panel for eOn-4prf",
    when_to_use: "eOn dest libeon_relax_engine.so is implemented; jury only",
    phases: [
        #{ title: "Review-4prf", detail: "three read-only votes; file every defect" },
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

let checkout = "/home/rgoswami/Git/Github/TheochemUI/eOn";
if args != () && args.root != () { checkout = args.root; }

phase("Review-4prf");
let jobs = [];
let n = 1;
while n <= 3 {
    let rp = "";
    rp += "You are Raft reviewer " + n.to_string() + " of 3 for eOn-4prf.\n";
    rp += "Read-only. Dest checkout " + checkout + " on feat/relax-engine-plugin.\n";
    rp += "vault_issue_show eOn-4prf and Read the org body. Grep and read_file include/eon/relax/eon_relax_engine.h client/relax/RelaxEngineAbi.cpp client/relax/HostSurfacePotential.h include/eon/Matter.h client/Matter.cpp client/NudgedElasticBand.cpp client/unit_tests/RelaxEngineAbiTest.cpp schema/eon_params.capnp.\n";
    rp += "File EVERY defect with vissue_create as a child of eOn-4prf BEFORE you vote. That includes nits, header hygiene, docs drift, and anything you would put in gaps.\n";
    rp += "accept=true only with file:line evidence AND zero children filed AND empty gaps.\n";
    rp += "ACCEPT only if ALL hold: (a) libeon_relax_engine.so exports eon_relax_create/run/step/reset/destroy, (b) Matter energy AND variance caches key on surface epoch (eOn-eubd), (c) MAX_UNCERTAINTY includes the product image (eOn-qijq) and a host variance-only product trips it, (d) create parses RelaxEngineParams kind tokens neb/saddle and unknown tokens fail closed (eOn-q2uz), (e) NULL config is documented NEB defaults, (f) production eonclient is not DT_NEEDED on the plugin, (g) gpr_optim production is not flipped, (h) plugin identity is VERSION+git.<40hex>+feat (eOn-zmrn), (i) fill_matter copies host masses when version.minor>=1 (eOn-2ub5), (j) SURFACE_FATAL makes the handle unusable (eOn-9cgq), (k) step BAND_* stamps a zero leftover outcome (eOn-q52t). Cite file:line. Open children must be filed before the vote.\n";
    rp += "Do not cargo/meson locally. Votes cite eOn-4prf plus child ids you created.\n";
    jobs.push(#{
        prompt: rp,
        label: "rev-4prf-" + n.to_string(),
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
let committed = yes == 3 && seen >= 3;
log("4prf review " + yes.to_string() + "/" + seen.to_string());
let rpt = "# eon-4prf-raft-review\n\n";
rpt += "committed=" + committed.to_string() + " review=" + yes.to_string() + "/" + seen.to_string() + "\n";
rpt += gaps;
let pth = write_scratch_file("raft-4prf.md", rpt);
complete(#{ path: pth, committed: committed, yes: yes, seen: seen });
