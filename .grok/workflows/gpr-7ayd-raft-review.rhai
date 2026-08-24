let meta = #{
    name: "gpr-7ayd-raft-review",
    description: "Unanimous-clean 3-reviewer land panel for gpr_optim-7ayd",
    when_to_use: "7ayd dest LBFGS consume is implemented; jury only",
    phases: [
        #{ title: "Review-7ayd", detail: "three read-only votes; file every defect" },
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
if root == "" { pause("verification", "Pass args.root — gpr_optim checkout."); }

phase("Review-7ayd");
let jobs = [];
let n = 1;
while n <= 3 {
    let rp = "";
    rp += "You are Raft reviewer " + n.to_string() + " of 3 for gpr_optim-7ayd.\n";
    rp += "Read-only. Checkout " + root + " on feat/activegp-predict-hotpath.\n";
    rp += "vault_issue_show gpr_optim-7ayd and vault_issue_children gpr_optim-7ayd. Also children of 88g9. Read the org bodies.\n";
    rp += "Grep and read_file dest /home/rgoswami/Git/Github/Rust/rgmin include/xts.h src/session.rs src/ffi.rs and gpr_optim gpr/ml/RgminLbfgs.h gpr/neb/DestLbfgsEngine.h bench/baselines/relax_baker_endpoints_uma.py tests/gpr/ml/RgminLbfgsTest.cpp tests/gpr/neb/DestLbfgsEngineTest.cpp.\n";
    rp += "File EVERY defect with vissue_create as a child of gpr_optim-7ayd BEFORE you vote.\n";
    rp += "accept=true only with file:line evidence AND zero children filed AND empty gaps. Open child gpr_optim-b8pc is the production-swap ticket and does not block this consume review.\n";
    rp += "ACCEPT only if ALL hold: (a) dest rgmin_minimize LBFGS is consumed by funcmin::RgminLbfgs, (b) DestLbfgsEngine exists and is tested vs gpmin twoLoopRecursion, eOn-like two-loop, and InternalLbfgsEngine, (c) gpNEB() still constructs InternalLbfgsEngine (gpr_optim-b8pc is a separate production-swap ticket, not landed), (d) Baker --minimizer dest is the default, ASE is fallback only, (e) SCG.inl is still default popt, (f) dest engine tests include RefreshFalseFailsClosed (positions restored) and AtomMaxmoveClipsPerAtom on a 6-vector. Read the interned terra 5758 artifacts at " + root + "/.grok/terra/5758-testlog.txt and " + root + "/.grok/terra/5758.out (PASSED 4 + 9, wrap adb46b6). Open child gpr_optim-b8pc does not block. File leftover CODE defects as children of gpr_optim-7ayd. A missing slurm path on this seat is not a code reject if those interned files confirm the names. Cite file:line.\n";
    rp += "Do not cargo/meson locally. Votes cite gpr_optim-7ayd plus child ids you created.\n";
    jobs.push(#{
        prompt: rp,
        label: "rev-7ayd-" + n.to_string(),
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
log("7ayd review " + yes.to_string() + "/" + seen.to_string());
let rpt = "# gpr-7ayd-raft-review\n\n";
rpt += "committed=" + committed.to_string() + " review=" + yes.to_string() + "/" + seen.to_string() + "\n";
rpt += gaps;
let pth = write_scratch_file("raft-7ayd.md", rpt);
complete(#{ path: pth, committed: committed, yes: yes, seen: seen });
