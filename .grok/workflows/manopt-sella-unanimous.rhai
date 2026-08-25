let meta = #{
    name: "manopt-sella-unanimous",
    description: "2 isolated implementers, 2 reviewers, vissue votes; reject files a child and one repair round",
    when_to_use: "Landing one rgmin-4ynv or rgsaddle-v20b child. Unanimous 2/2 accept empty gaps only.",
    phases: [
        #{ title: "Implement", detail: "two isolated implementers" },
        #{ title: "Review", detail: "two reviewers vote; reject files a child" },
        #{ title: "Repair", detail: "two implementers close filed children" },
        #{ title: "Review2", detail: "two reviewers vote again" },
    ],
};

let impl_schema = #{
    "type": "object",
    "required": ["ok", "summary", "verify", "files"],
    "properties": #{
        "ok": #{ "type": "boolean" },
        "summary": #{ "type": "string" },
        "verify": #{ "type": "string" },
        "files": #{ "type": "string" },
    },
};

let vote_schema = #{
    "type": "object",
    "required": ["accept", "evidence", "gaps", "vote"],
    "properties": #{
        "accept": #{ "type": "boolean" },
        "evidence": #{ "type": "string" },
        "gaps": #{ "type": "string" },
        "vote": #{ "type": "string" },
    },
};

if args == () { pause("verification", "Pass args.ticket and args.root."); }
let ticket = args.ticket;
let root = args.root;
if ticket == () || ticket == "" { pause("verification", "Pass args.ticket — a rgmin or rgsaddle child id."); }
if root == () || root == "" { pause("verification", "Pass args.root — rgmin or rgsaddle checkout."); }
let branch = "feat/irc-session";
if args.branch != () && args.branch != "" { branch = args.branch; }

fn hard() {
    let s = "";
    s += "HARD CONSTRAINTS:\n";
    s += "- NEVER cargo/cmake/meson/ninja/make locally. Builds and tests only on rg.terra.\n";
    s += "- NEVER rm outside /tmp; use rtrash. NEVER gio trash.\n";
    s += "- No AI attribution. No public GH/GL issue or PR writes.\n";
    s += "- Conventional commits as you go. Push HaoZeke / OmniPotentRPC feature branch only.\n";
    s += "- Ambient vectors through rgmin vecops (dlpk). par/rayon for reductions.\n";
    s += "- Reserved rgmin tokens 7-10 (grassmann/hyperbolic/spd) stay unused.\n";
    s += "- Do not mark the vissue DONE. Parent does that after 2/2 accept empty gaps.\n";
    s += "- File reviewer defects as children of the ticket BEFORE voting.\n";
    s += "- accept=true only with file:line evidence, zero children filed this turn, empty gaps.\n";
    s += "- Cast vissue vote ID --for accept or --for reject after the write.\n";
    s
}

fn impl_prompt(which, ticket, root, branch) {
    let p = "";
    p += "You are implementer " + which + " of 2 for " + ticket + ".\n";
    p += hard();
    p += "Create your own git worktree of " + root + " on " + branch + " under /tmp/ms-" + which + "-" + ticket + " so the other implementer cannot collide.\n";
    p += "Do not write the shared checkout at " + root + ".\n";
    p += "Run: vissue show " + ticket + " and Read the org body. Claim STARTED if TODO.\n";
    p += "Read vissue children " + ticket + " and close every open child that is a real defect.\n";
    p += "Read https://github.com/NicolasBoumal/manopt or /home/rgoswami/Git/Github/Python/sella as the ticket names.\n";
    p += "Read rgmin src/manifold and src/vecops.rs. Do not invent a second vector stack.\n";
    p += "TDD: write a failing unit test that the point stays on the set (or the Sella contract holds), then the code.\n";
    p += "Commit on this worktree. Do not merge to the parent checkout. Do not touch unrelated tickets.\n";
    p += "ok=true if the factory/feature is in the worktree with tests (already committed counts). ok=false only if it is missing.\n";
    p += "Return ok, summary, verify (what you would run on rg.terra), files touched.\n";
    p
}

fn review_prompt(which, ticket, root, branch, impl_note) {
    let p = "";
    p += "You are reviewer " + which + " of 2 for " + ticket + ".\n";
    p += hard();
    p += "Read-only on " + root + " branch " + branch + ".\n";
    p += "vissue show " + ticket + " and vissue children " + ticket + ". Read those org bodies.\n";
    p += "Implementer note: " + json_encode(impl_note) + "\n";
    p += "Grep and read_file the shipped files. Do not vote from memory.\n";
    p += "File EVERY defect as a child of " + ticket + " BEFORE you vote, including nits.\n";
    p += "If this seat cannot mint vissues, put TITLE :: file:line :: verify in gaps so the parent can file.\n";
    p += "Then: vissue vote " + ticket + " --for accept   OR   vissue vote " + ticket + " --for reject\n";
    p += "accept=true only if the feature contract is in the tree, tests exist, dlpk/vecops used, AND gaps is empty.\n";
    p += "If you filed any child, accept=false, vote=reject, and put those ids in gaps.\n";
    p += "Return accept, evidence (file:line), gaps, vote (accept or reject).\n";
    p
}

fn panel_clean(votes) {
    let yes = 0;
    let seen = 0;
    for v in votes {
        if v != () && v.success && v.output.accept != () {
            seen += 1;
            let g = v.output.gaps;
            let clean = g == () || g == "";
            if v.output.accept == true && clean { yes += 1; }
        }
    }
    yes >= 2 && seen >= 2
}

fn gap_text(votes) {
    let out = "";
    for v in votes {
        if v != () && v.success && v.output.gaps != () && v.output.gaps != "" {
            out += v.output.gaps;
            out += "\n";
        }
    }
    out
}

phase("Implement");
let impl_jobs = [];
impl_jobs.push(#{
    prompt: impl_prompt("A", ticket, root, branch),
    label: "impl-A",
    capability_mode: "all",
    isolation_worktree: false,
    output_schema: impl_schema,
});
impl_jobs.push(#{
    prompt: impl_prompt("B", ticket, root, branch),
    label: "impl-B",
    capability_mode: "all",
    isolation_worktree: false,
    output_schema: impl_schema,
});
let impls = parallel(impl_jobs);
fn impl_usable(slot) {
    if slot == () || !slot.success || slot.output == () { return false; }
    if slot.output.ok == true { return true; }
    let files = slot.output.files;
    files != () && files != ""
}
let a_ok = impl_usable(impls[0]);
let b_ok = impl_usable(impls[1]);
if !a_ok && !b_ok {
    let rpt0 = "# manopt-sella-unanimous\n\nticket=" + ticket + "\nboth implementers failed\n";
    let p0 = write_scratch_file("manopt-sella.md", rpt0);
    complete(#{ path: p0, committed: false, ticket: ticket, stage: "implement" });
}

let sum_a = "";
let sum_b = "";
if impls[0] != () && impls[0].success && impls[0].output.summary != () { sum_a = impls[0].output.summary; }
if impls[1] != () && impls[1].success && impls[1].output.summary != () { sum_b = impls[1].output.summary; }
let impl_note = "A=" + sum_a + " | B=" + sum_b;

phase("Review");
let rev_jobs = [];
rev_jobs.push(#{
    prompt: review_prompt("1", ticket, root, branch, impl_note),
    label: "rev-1",
    capability_mode: "read-write",
    output_schema: vote_schema,
});
rev_jobs.push(#{
    prompt: review_prompt("2", ticket, root, branch, impl_note),
    label: "rev-2",
    capability_mode: "read-write",
    output_schema: vote_schema,
});
let revs = parallel(rev_jobs);
let clean1 = panel_clean(revs);
let gaps1 = gap_text(revs);
log("review1 clean=" + clean1.to_string());

if clean1 {
    let rpt = "# manopt-sella-unanimous\n\nticket=" + ticket + "\nround=1\nunanimous=true\n";
    let pth = write_scratch_file("manopt-sella.md", rpt);
    complete(#{ path: pth, committed: true, ticket: ticket, unanimous: true, round: 1 });
}

phase("Repair");
let fix_jobs = [];
let fp = impl_prompt("A-repair", ticket, root, branch);
fp += "Round 2. Close every child named here: " + json_encode(gaps1) + "\n";
fix_jobs.push(#{
    prompt: fp,
    label: "fix-A",
    capability_mode: "all",
    isolation_worktree: false,
    output_schema: impl_schema,
});
let fp2 = impl_prompt("B-repair", ticket, root, branch);
fp2 += "Round 2. Close every child named here: " + json_encode(gaps1) + "\n";
fix_jobs.push(#{
    prompt: fp2,
    label: "fix-B",
    capability_mode: "all",
    isolation_worktree: false,
    output_schema: impl_schema,
});
let fixes = parallel(fix_jobs);
let fix_note = gaps1;
if fixes[0] != () && fixes[0].success && fixes[0].output.summary != () {
    fix_note += " | A=";
    fix_note += fixes[0].output.summary;
}
if fixes[1] != () && fixes[1].success && fixes[1].output.summary != () {
    fix_note += " | B=";
    fix_note += fixes[1].output.summary;
}

phase("Review2");
let rev2_jobs = [];
rev2_jobs.push(#{
    prompt: review_prompt("1b", ticket, root, branch, fix_note),
    label: "rev2-1",
    capability_mode: "read-write",
    output_schema: vote_schema,
});
rev2_jobs.push(#{
    prompt: review_prompt("2b", ticket, root, branch, fix_note),
    label: "rev2-2",
    capability_mode: "read-write",
    output_schema: vote_schema,
});
let revs2 = parallel(rev2_jobs);
let clean2 = panel_clean(revs2);
let gaps2 = gap_text(revs2);
log("review2 clean=" + clean2.to_string());

let rpt = "# manopt-sella-unanimous\n\n";
rpt += "ticket=" + ticket + "\n";
rpt += "round=2\n";
rpt += "unanimous=" + clean2.to_string() + "\n";
rpt += gaps2;
let pth = write_scratch_file("manopt-sella.md", rpt);
complete(#{ path: pth, committed: clean2, ticket: ticket, unanimous: clean2, round: 2 });
