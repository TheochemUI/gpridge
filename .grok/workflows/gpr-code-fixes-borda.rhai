let meta = #{
    name: "gpr-code-fixes-borda",
    description: "Review remaining gpr_optim code fixes then five-voter Borda slate",
    when_to_use: "After Sexpat/EMPTY/CLI/SIDPP/bindings implementers land; rank leftover defects",
    phases: [
        #{ title: "Review", detail: "one reviewer per remaining ticket" },
        #{ title: "Order", detail: "five Borda voters; host tallies" },
    ],
};

let findings_schema = #{
    "type": "object",
    "required": ["findings"],
    "properties": #{
        "findings": #{ "type": "array", "maxItems": 8, "items": #{
            "type": "object",
            "required": ["file", "issue"],
            "properties": #{
                "file": #{ "type": "string" },
                "issue": #{ "type": "string" },
                "severity": #{ "type": "string" },
                "verdict": #{ "type": "string" },
            },
        }},
    },
};

let order_schema = #{
    "type": "object",
    "required": ["node_id", "order", "rationale"],
    "properties": #{
        "node_id": #{ "type": "integer" },
        "order": #{
            "type": "array",
            "minItems": 0,
            "maxItems": 16,
            "items": #{ "type": "string" },
        },
        "rationale": #{ "type": "string" },
    },
};

let root = "/home/rgoswami/Git/Github/TheochemUI/gpr_optim";
if args != () && args.root != () { root = args.root; }
if root == "" { pause("verification", "Pass args.root — gpr_optim checkout."); }

let tickets = [
    #{
        id: "h8w2",
        title: "Sexpat Laplace energy Kff untruncate",
        files: "gpr/covariance_functions/SexpatCF.cpp evaluateCrossBlockGeometry case 0 and evaluateCrossBlockGeometryShared case 0; calculateCovarianceMatrix Highway threshold; DKff[0] from shared_kernel",
        rule: "ACCEPT only if every live energy K path keeps the raw SE kernel. DBL_EPSILON flush of k is REJECT. truncateValue is not REJECT if uncalled. Highway name se_kernel_exp_truncate_sq is not REJECT if threshold is 0.0.",
    },
    #{
        id: "dqb1",
        title: "EMPTY pairtype skip in compiled gpr/",
        files: "gpr/auxiliary/Distance.cpp cacheInverseDistances; gpr/auxiliary/Gradient.cpp both calculateGradient* functions; gpr/auxiliary/InverseDistanceDescriptor.cpp all compute/jacobian/hessian/dimension; gpr/covariance_functions/SexpatCF.cpp inv_l2 pair enumeration; gpr/ml/RFFModel.cpp s2(pt[f]); gpr/ml/gp/Decompose.cpp feat_pt",
        rule: "ACCEPT only if no compiled indexer does lengthScale.data()+pt or D1[pt] or s2(pt) with pt==EMPTY. Descriptor dimension must match compute after skips.",
    },
    #{
        id: "klwa",
        title: "C API and Python from_rgpot",
        files: "gpr/capi/gpr_optim_c.h; python/gpr_optim/_core.cpp; python/gpr_optim/_api.py; gpr/potentials/PotentialWrapper.h from_rgpot; meson.build capi sources",
        rule: "ACCEPT only if a C or Python caller can attach an rgpot PES the same way main.cpp does. Missing symbol is REJECT.",
    },
    #{
        id: "tests",
        title: "EMPTY numeric, potential-without-pos exit 1, SIDPP force_tol, Sexpat sub-epsilon K",
        files: "tests/gpr/auxiliary/DistanceTest.cpp; tests/gpr/ml/RFFModelTest.cpp; tests/gpr/GprdCliTest.cpp; tests/gpr/neb/IDPPTest.cpp; tests/gpr/covariance_functions/SexpatCFTest.cpp",
        rule: "ACCEPT a test only if it is present and asserts the named observable. Missing assertion is a finding.",
    },
];

phase("Review");
let jobs = [];
let ti = 0;
while ti < tickets.len() {
    let t = tickets[ti];
    let p = "";
    p += "You are remaining-fix reviewer " + (ti + 1).to_string() + " of 4.\n";
    p += "Checkout: " + root + "\n";
    p += "Ticket: " + t.id + " — " + t.title + "\n";
    p += "Read-only. Use read_file and grep. Do not answer from memory.\n";
    p += "Compiled tree is gpr/ (meson and CMake). Ignore unused top-level twins unless meson compiles them.\n";
    p += "Files: " + t.files + "\n";
    p += "Rule: " + t.rule + "\n";
    p += "Cite file:line. severity is bug, suggestion, or nit.\n";
    p += "verdict is ACCEPT or REJECT for this ticket.\n";
    p += "Do not build. Do not edit. Empty findings is valid only after you read the files.\n";
    p += "Return at most 8 findings as {file, issue, severity, verdict}.\n";
    jobs.push(#{
        prompt: p,
        label: "review-" + t.id,
        capability_mode: "read-only",
        output_schema: findings_schema,
    });
    ti += 1;
}
let results = parallel(jobs);

let raw = [];
for r in results {
    if r != () && r.success && r.output.findings != () {
        for f in r.output.findings { raw.push(f); }
    }
}
log(raw.len().to_string() + " raw findings from ticket reviewers");

let uniques = [];
let seen_f = #{};
let dropped = 0;
for f in raw {
    if f == () { continue; }
    if f.file == () || f.issue == () { continue; }
    if type_of(f.file) != "string" || type_of(f.issue) != "string" { continue; }
    let dk = f.file + "|";
    dk += f.issue;
    if seen_f[dk] != () { continue; }
    if uniques.len() >= 24 {
        dropped += 1;
        continue;
    }
    seen_f[dk] = true;
    let sev = "";
    if f.severity != () && type_of(f.severity) == "string" { sev = f.severity; }
    let verd = "";
    if f.verdict != () && type_of(f.verdict) == "string" { verd = f.verdict; }
    let key = "f" + uniques.len().to_string();
    uniques.push(#{
        key: key,
        file: f.file,
        issue: f.issue,
        severity: sev,
        verdict: verd,
    });
}
if dropped > 0 {
    log("dropped unique findings past 24: " + dropped.to_string());
}
log("unique findings=" + uniques.len().to_string());

if uniques.len() == 0 {
    let empty = "# gpr-code-fixes-borda\n\nunique=0\n";
    let pth0 = write_scratch_file("gpr-fixes-borda.md", empty);
    complete(#{ path: pth0, ok: true, unique: 0, voters: 0, slate: [] });
}

let packed = json_encode(uniques);

phase("Order");
let vjobs = [];
let vn = 1;
while vn <= 5 {
    let vp = "";
    vp += "You are Borda voter " + vn.to_string() + " of 5 on remaining gpr_optim code fixes.\n";
    vp += "Checkout: " + root + "\n";
    vp += "Read-only. Rank finding keys by fix-first value for correctness of Sexpat Gram, EMPTY indexers, bindings, tests.\n";
    vp += "order is an array of keys such as f0, f1. Use only keys from this JSON.\n";
    vp += packed + "\n";
    vp += "node_id=" + vn.to_string() + ". rationale cites file:line.\n";
    vp += "Missing vote is no. Do not invent keys. Do not build.\n";
    vjobs.push(#{
        prompt: vp,
        label: "borda-" + vn.to_string(),
        capability_mode: "read-only",
        output_schema: order_schema,
    });
    vn += 1;
}
let votes = parallel(vjobs);

let k = uniques.len();
let scores = [];
let si = 0;
while si < k {
    scores.push(0);
    si += 1;
}
let key_pos = #{};
let ui = 0;
while ui < uniques.len() {
    key_pos[uniques[ui].key] = ui;
    ui += 1;
}

let usable = 0;
for v in votes {
    if v == () { continue; }
    if !v.success { continue; }
    if v.output.order == () { continue; }
    let seen_k = #{};
    let pos = 0;
    for key in v.output.order {
        if type_of(key) != "string" { continue; }
        if seen_k[key] != () { continue; }
        if key_pos[key] == () { continue; }
        seen_k[key] = true;
        let idx = key_pos[key];
        scores[idx] = scores[idx] + (k - pos);
        pos += 1;
    }
    if pos > 0 { usable += 1; }
}
log("usable Borda ballots=" + usable.to_string());

let slate = [];
let placed = #{};
let pick = 0;
while pick < uniques.len() {
    let best = -1;
    let best_score = -1;
    let bi = 0;
    while bi < uniques.len() {
        if placed[uniques[bi].key] != () {
            bi += 1;
            continue;
        }
        if scores[bi] > best_score {
            best_score = scores[bi];
            best = bi;
        }
        bi += 1;
    }
    if best < 0 { break; }
    placed[uniques[best].key] = true;
    slate.push(#{
        key: uniques[best].key,
        score: scores[best],
        file: uniques[best].file,
        issue: uniques[best].issue,
        verdict: uniques[best].verdict,
    });
    pick += 1;
}

let report = "# gpr-code-fixes-borda\n\n";
report += "unique=" + uniques.len().to_string() + " voters=" + usable.to_string() + "\n\n";
for row in slate {
    report += "- " + row.key + " score=" + row.score.to_string();
    report += " " + row.file + " :: " + row.issue + "\n";
}
let pth = write_scratch_file("gpr-fixes-borda.md", report);
complete(#{ path: pth, ok: true, unique: uniques.len(), voters: usable, slate: slate });
