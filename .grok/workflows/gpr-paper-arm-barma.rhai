let meta = #{
    name: "gpr-paper-arm-barma",
    description: "BARMA-12: is map_scg_hssvd_nonorm scientifically the JCIM RECORD arm",
    when_to_use: "Before treating the 548-cell Elja matrix as certified JCIM record",
    phases: [
        #{ title: "Review", detail: "twelve independent accept/reject votes" },
    ],
};

let vote_schema = #{
    "type": "object",
    "required": ["accept", "evidence", "rank1", "rank2", "rank3", "gaps"],
    "properties": #{
        "accept": #{ "type": "boolean" },
        "evidence": #{ "type": "string" },
        "rank1": #{ "type": "string" },
        "rank2": #{ "type": "string" },
        "rank3": #{ "type": "string" },
        "gaps": #{ "type": "string" },
    },
};

let root = "/home/rgoswami/Git/Github/TheochemUI/gpr_optim";
if args != () {
    if args.root != () { root = args.root; }
}

phase("Review");
let jobs = [];
let n = 1;
while n <= 12 {
    let p = "";
    p += "You are BARMA voter " + n.to_string() + " of 12.\n";
    p += "Read-only. Repo: " + root + "\n";
    p += "Question: is it scientifically valid to treat the running 548-cell Elja campaign as the certified JCIM RECORD for map_scg_hssvd_nonorm?\n";
    p += "This is NOT a YAML-identity check. Citing only that paper_campaign.yaml says decision: record is a FAIL vote.\n";
    p += "You MUST read with read_file/grep before voting:\n";
    p += "1) bench/repro/config/paper_campaign.yaml (restrict_configs + history.decision + hermes baseline comment)\n";
    p += "2) bench/elja/profile_history.csv baker02_np16_cut / paper_fixture_baker02_oie_pair lines\n";
    p += "3) at least one d016 map_lbfgs_hssvd row so you do not confuse the speed arm with the paper arm\n";
    p += "4) bench/elja/baselines/sella_gprd_jctc.csv header: method=GPRD, dimer_rot=lbfgs is Sella geometry, NOT this repo hyperparameter_mode\n";
    p += "5) bench/elja/workflow/scripts/run_one.sh latest_endpoint / latest_accurate_calls\n";
    p += "6) gpr/AtomicDimer.cpp writeDimerCampaignSummary / shouldLogDimerFinalState / logPhaseTimingSummary\n";
    p += "Live finished Hermes cells on Elja job 1790983 (rc=0, Final convergence printed, endpoint_eV=null, accurate_calls=null):\n";
    p += "  hermes_doublet_163 evals=40 outer=36 wall=2777s ; JCTC doublet 163 pes=40 iter=33 t=765s\n";
    p += "  hermes_doublet_184 evals=46 outer=42 wall=2543s ; JCTC doublet 184 pes=41 iter=33 t=3789s\n";
    p += "  hermes_singlet_007 evals=57 outer=53 wall=2807s ; JCTC singlet 007 pes=35 iter=30 t=3039s\n";
    p += "  hermes_singlet_175 evals=41 outer=37 wall=1709s ; JCTC singlet 175 pes=26 iter=19 t=325s\n";
    p += "  hermes_singlet_178 evals=45 outer=41 wall=2003s ; JCTC singlet 178 pes=24 iter=16 t=455s\n";
    p += "Do not treat JCTC tot_time as a parity ceiling (paper_campaign.yaml forbids attaching sella_gprd_jctc.csv as pes_calls-1).\n";
    p += "accept=true ONLY if every item below is cited with file:line:\n";
    p += "- Baker02 GP-OIE np16 accepted hyperparameter_mode=scg with --gp-hssvd true --gp-no-output-norm true (not lbfgs)\n";
    p += "- d016 map_lbfgs_hssvd is a different arm (speed / max_accurate_calls envelope)\n";
    p += "- JCTC dimer_rot=lbfgs is Sella's rotator, not a vote to switch our hyperparameter_mode to lbfgs\n";
    p += "- missing endpoint_eV is a logging gap (energy printed only at DEBUG_L1+ until writeDimerCampaignSummary); rc=0 plus Final convergence is not a failed saddle\n";
    p += "- you still judge the live cells scientifically: extra PES calls vs JCTC on 007/175/178 do not by themselves switch the RECORD arm, and walls are SCG+HS-SVD cost\n";
    p += "accept=false if: you only cited YAML decision:record; you cannot distinguish Sella LBFGS rotation from SCG hyperparameters; you treat missing endpoint_eV as a failed saddle; or Baker02 accepted a different hyperparameter_mode.\n";
    p += "rank1/rank2/rank3 = leftover gaps as file:line (logging, walls, extra calls), not new Baker science settings.\n";
    p += "Do not invent cheaper Baker/Hermes settings. Do not cargo/meson build. No AI attribution.\n";
    jobs.push(#{
        prompt: p,
        label: "barma-" + n.to_string(),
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
        if v.output.accept == true { yes += 1; }
        if v.output.gaps != () && v.output.gaps != "" {
            gaps += v.output.gaps;
            gaps += "\n";
        }
    }
}
let committed = yes >= 7 && seen >= 12;
let rpt = "# gpr-paper-arm-barma\n\n";
rpt += "arm=map_scg_hssvd_nonorm\n";
rpt += "committed=" + committed.to_string() + " yes=" + yes.to_string() + "/" + seen.to_string() + "\n";
rpt += gaps;
let pth = write_scratch_file("barma-paper-arm.md", rpt);
complete(#{ path: pth, ok: committed, yes: yes, seen: seen, arm: "map_scg_hssvd_nonorm" });
