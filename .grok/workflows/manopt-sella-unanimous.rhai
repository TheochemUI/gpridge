let meta = #{
    name: "manopt-sella-unanimous",
    description: "2 implementers, 12 BARMA, Borda, pyseldon trace, raft 3/3 unanimous land for one manopt/Sella vissue",
    when_to_use: "Landing one rgmin-4ynv or rgsaddle-v20b child. Unanimous empty-gaps only.",
    phases: [
        #{ title: "Implement", detail: "two isolated implementers" },
        #{ title: "Borda", detail: "twelve rank the two trees" },
        #{ title: "Apply", detail: "merge the Borda winner into root" },
        #{ title: "BARMA", detail: "twelve reviewers file children then vote" },
        #{ title: "Seldon", detail: "record the 12-vote trace; host bar stays unanimous" },
        #{ title: "Land", detail: "three raft reviewers; all accept empty gaps" },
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

let rank_schema = #{
    "type": "object",
    "required": ["first", "evidence"],
    "properties": #{
        "first": #{ "type": "string" },
        "evidence": #{ "type": "string" },
    },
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

let apply_schema = #{
    "type": "object",
    "required": ["ok", "sha", "summary"],
    "properties": #{
        "ok": #{ "type": "boolean" },
        "sha": #{ "type": "string" },
        "summary": #{ "type": "string" },
    },
};

let seldon_schema = #{
    "type": "object",
    "required": ["ok", "trace", "unanimous_host"],
    "properties": #{
        "ok": #{ "type": "boolean" },
        "trace": #{ "type": "string" },
        "unanimous_host": #{ "type": "boolean" },
    },
};

if args == () { pause("verification", "Pass args.ticket and args.root."); }
let ticket = args.ticket;
let root = args.root;
if ticket == () || ticket == "" { pause("verification", "Pass args.ticket — a rgmin or rgsaddle child id."); }
if root == () || root == "" { pause("verification", "Pass args.root — rgmin or rgsaddle checkout."); }
let branch = "feat/scg-c-abi";
if args.branch != () && args.branch != "" { branch = args.branch; }
let worktree = root;
if args.worktree != () && args.worktree != "" { worktree = args.worktree; }

fn hard() {
    let s = "";
    s += "HARD CONSTRAINTS:\n";
    s += "- NEVER cargo/cmake/meson/ninja/make locally. Builds and tests only on rg.terra.\n";
    s += "- NEVER rm outside /tmp; use rtrash. NEVER gio trash.\n";
    s += "- No AI attribution. No public GH/GL issue or PR writes.\n";
    s += "- Conventional commits as you go. Push HaoZeke / OmniPotentRPC feature branch only.\n";
    s += "- Ambient vectors through rgmin vecops (dlpk). par/rayon for reductions.\n";
    s += "- Do not mark the vissue DONE. Parent does that after land is unanimous clean.\n";
    s += "- File reviewer defects as children of the ticket BEFORE voting.\n";
    s += "- accept=true only with file:line evidence, zero children filed this turn, empty gaps.\n";
    s
}

fn impl_prompt(which, ticket, root, branch, worktree) {
    let p = "";
    p += "You are implementer " + which + " of 2 for " + ticket + ".\n";
    p += hard();
    p += "Work only in " + worktree + " on " + branch + ".\n";
    p += "Do not write the shared checkout at " + root + " unless worktree equals root.\n";
    p += "vault_issue_show " + ticket + " and Read the org body. Claim the ticket STARTED if TODO.\n";
    p += "Read https://github.com/NicolasBoumal/manopt or /home/rgoswami/Git/Github/Python/sella as the ticket names.\n";
    p += "Read rgmin src/manifold and src/vecops.rs. Do not invent a second vector stack.\n";
    p += "TDD: write a failing unit test that the point stays on the set (or the solver step is Riemannian), then the code.\n";
    p += "Commit on this worktree. Do not merge to the parent checkout. Do not touch unrelated tickets.\n";
    p += "Return ok, summary, verify (what you would run on rg.terra), files touched.\n";
    p
}

phase("Implement");
let impl_jobs = [];
impl_jobs.push(#{
    prompt: impl_prompt("A", ticket, root, branch, worktree),
    label: "impl-A",
    capability_mode: "read-write",
    isolation_worktree: true,
    output_schema: impl_schema,
});
impl_jobs.push(#{
    prompt: impl_prompt("B", ticket, root, branch, worktree),
    label: "impl-B",
    capability_mode: "read-write",
    isolation_worktree: true,
    output_schema: impl_schema,
});
let impls = parallel(impl_jobs);
let a_ok = impls[0] != () && impls[0].success && impls[0].output.ok == true;
let b_ok = impls[1] != () && impls[1].success && impls[1].output.ok == true;
if !a_ok && !b_ok {
    let rpt0 = "# manopt-sella-unanimous\n\nticket=" + ticket + "\nboth implementers failed\n";
    let p0 = write_scratch_file("manopt-sella.md", rpt0);
    complete(#{ path: p0, committed: false, ticket: ticket, stage: "implement" });
}

phase("Borda");
let sum_a = "";
let sum_b = "";
if impls[0] != () && impls[0].success && impls[0].output.summary != () { sum_a = impls[0].output.summary; }
if impls[1] != () && impls[1].success && impls[1].output.summary != () { sum_b = impls[1].output.summary; }
let rank_jobs = [];
let ri = 1;
while ri <= 12 {
    let rp = "";
    rp += "You are Borda voter " + ri.to_string() + " of 12 for " + ticket + ".\n";
    rp += "Read-only. Rank the two isolated implementations. first must be exactly A, B, or neither.\n";
    rp += "A summary: " + json_encode(sum_a) + "\n";
    rp += "B summary: " + json_encode(sum_b) + "\n";
    rp += "Read the ticket body and the rgmin/rgsaddle tree at " + root + ".\n";
    rp += "Score the implementation that matches the factory/feature contract, uses dlpk/vecops, and has tests.\n";
    rp += "If neither is independently correct, first=neither.\n";
    rank_jobs.push(#{
        prompt: rp,
        label: "borda-" + ri.to_string(),
        capability_mode: "read-only",
        output_schema: rank_schema,
    });
    ri += 1;
}
let ranks = parallel(rank_jobs);
let score_a = 0;
let score_b = 0;
let seen_r = 0;
for r in ranks {
    if r != () && r.success && r.output.first != () {
        seen_r += 1;
        if r.output.first == "A" { score_a += 1; }
        if r.output.first == "B" { score_b += 1; }
    }
}
let winner = "neither";
if score_a > score_b && a_ok { winner = "A"; }
if score_b > score_a && b_ok { winner = "B"; }
if score_a == score_b && a_ok && !b_ok { winner = "A"; }
if score_a == score_b && b_ok && !a_ok { winner = "B"; }
log("borda A=" + score_a.to_string() + " B=" + score_b.to_string() + " winner=" + winner + " seen=" + seen_r.to_string());
if winner == "neither" {
    let rpt1 = "# manopt-sella-unanimous\n\nticket=" + ticket + "\nborda winner=neither\n";
    let p1 = write_scratch_file("manopt-sella.md", rpt1);
    complete(#{ path: p1, committed: false, ticket: ticket, stage: "borda", score_a: score_a, score_b: score_b });
}

phase("Apply");
let win_sum = sum_a;
if winner == "B" { win_sum = sum_b; }
let ap = "";
ap += "Apply Borda winner " + winner + " for " + ticket + " from " + worktree + " into " + root + " on " + branch + ".\n";
ap += hard();
ap += "Winner summary: " + json_encode(win_sum) + "\n";
ap += "The implementers used isolation worktrees. Cherry-pick or copy their committed files into " + root + ".\n";
ap += "Do not invent new behavior. Keep dlpk/vecops/rayon. Conventional commit. Do not mark DONE.\n";
let applied = agent(ap, #{
    label: "apply-winner",
    capability_mode: "read-write",
    output_schema: apply_schema,
});
let applied_ok = applied != () && applied.success && applied.output.ok == true;
if !applied_ok {
    let rpt2 = "# manopt-sella-unanimous\n\nticket=" + ticket + "\napply failed\n";
    let p2 = write_scratch_file("manopt-sella.md", rpt2);
    complete(#{ path: p2, committed: false, ticket: ticket, stage: "apply" });
}

phase("BARMA");
let barma_jobs = [];
let bi = 1;
while bi <= 12 {
    let bp = "";
    bp += "You are BARMA voter " + bi.to_string() + " of 12 for " + ticket + ".\n";
    bp += hard();
    bp += "Read-only. Checkout " + root + " on " + branch + ".\n";
    bp += "vault_issue_show " + ticket + " and vault_issue_children " + ticket + ". Read those org bodies.\n";
    bp += "Grep and read_file the shipped files named in the ticket. Do not vote from memory.\n";
    bp += "File EVERY defect as a child of " + ticket + " BEFORE you vote, including nits.\n";
    bp += "If this seat cannot mint vissues, put TITLE :: file:line :: verify in gaps so the parent can file.\n";
    bp += "accept=true only if the feature contract is in the tree, tests exist, dlpk/vecops used, AND gaps is empty.\n";
    bp += "If you filed any child, accept=false and put those ids in gaps.\n";
    barma_jobs.push(#{
        prompt: bp,
        label: "barma-" + bi.to_string(),
        capability_mode: "read-only",
        output_schema: vote_schema,
    });
    bi += 1;
}
let barma = parallel(barma_jobs);
let yes12 = 0;
let seen12 = 0;
let gaps12 = "";
for v in barma {
    if v != () && v.success && v.output.accept != () {
        seen12 += 1;
        let g = v.output.gaps;
        let clean = g == () || g == "";
        if v.output.accept == true && clean { yes12 += 1; }
        if !clean {
            gaps12 += g;
            gaps12 += "\n";
        }
    }
}
let barma_unanimous = yes12 >= 12 && seen12 >= 12;
log("barma " + yes12.to_string() + "/" + seen12.to_string());

phase("Seldon");
let sp = "";
sp += "Record the 12 BARMA votes for " + ticket + " as a seldon/pyseldon opinion-dynamics trace.\n";
sp += "Host Borda and the fail-closed unanimous jury stay in this workflow. They are not Seldon models.\n";
sp += "yes=" + yes12.to_string() + " seen=" + seen12.to_string() + " gaps=" + json_encode(gaps12) + "\n";
sp += "If a pyseldon or seldon CLI exists, write a TOML config and run it; put the output path in trace.\n";
sp += "If the CLI is missing, set ok=true, trace=host-only, and still set unanimous_host to whether yes==12 and seen==12.\n";
sp += "Never flip a host reject to accept from a DeGroot average.\n";
let seld = agent(sp, #{
    label: "seldon-trace",
    capability_mode: "execute",
    output_schema: seldon_schema,
});
let host_unanimous = barma_unanimous;
if seld != () && seld.success && seld.output.unanimous_host == false { host_unanimous = false; }
if !host_unanimous {
    let rpt3 = "# manopt-sella-unanimous\n\n";
    rpt3 += "ticket=" + ticket + "\n";
    rpt3 += "barma=" + yes12.to_string() + "/" + seen12.to_string() + "\n";
    rpt3 += "winner=" + winner + "\n";
    rpt3 += gaps12;
    let p3 = write_scratch_file("manopt-sella.md", rpt3);
    complete(#{ path: p3, committed: false, ticket: ticket, stage: "barma", yes: yes12, seen: seen12 });
}

phase("Land");
let land_jobs = [];
let li = 1;
while li <= 3 {
    let lp = "";
    lp += "You are Raft land reviewer " + li.to_string() + " of 3 for " + ticket + ".\n";
    lp += hard();
    lp += "Read-only. Checkout " + root + " on " + branch + ".\n";
    lp += "vault_issue_show " + ticket + " and vault_issue_children " + ticket + ".\n";
    lp += "BARMA already reported 12/12 clean. Confirm independently. File any leftover defect as a child.\n";
    lp += "accept=true only with empty gaps and no open children.\n";
    land_jobs.push(#{
        prompt: lp,
        label: "land-" + li.to_string(),
        capability_mode: "read-only",
        output_schema: vote_schema,
    });
    li += 1;
}
let land = parallel(land_jobs);
let yes3 = 0;
let seen3 = 0;
let gaps3 = "";
for v in land {
    if v != () && v.success && v.output.accept != () {
        seen3 += 1;
        let g = v.output.gaps;
        let clean = g == () || g == "";
        if v.output.accept == true && clean { yes3 += 1; }
        if !clean {
            gaps3 += g;
            gaps3 += "\n";
        }
    }
}
let committed = yes3 >= 3 && seen3 >= 3;
log("land " + yes3.to_string() + "/" + seen3.to_string() + " committed=" + committed.to_string());
let rpt = "# manopt-sella-unanimous\n\n";
rpt += "ticket=" + ticket + "\n";
rpt += "winner=" + winner + " bordaA=" + score_a.to_string() + " bordaB=" + score_b.to_string() + "\n";
rpt += "barma=" + yes12.to_string() + "/" + seen12.to_string() + "\n";
rpt += "land=" + yes3.to_string() + "/" + seen3.to_string() + "\n";
rpt += "committed=" + committed.to_string() + "\n";
rpt += gaps3;
let pth = write_scratch_file("manopt-sella.md", rpt);
complete(#{ path: pth, committed: committed, ticket: ticket, yes: yes3, seen: seen3, winner: winner });
