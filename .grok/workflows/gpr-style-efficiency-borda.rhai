let meta = #{
    name: "gpr-style-efficiency-borda",
    description: "Six style and efficiency reviewers then five Borda voters on gpr_optim science files",
    when_to_use: "After gpr-code-audit-borda; rank style and efficiency fixes before implementers",
    phases: [
        #{ title: "Review", detail: "three style plus three efficiency reviewers" },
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

let dims = [
    "style: comments, naming, and three-config sprawl in gpr/AtomicDimer.cpp and gpr/dimer/Dimer.cpp",
    "style: GPNEB.cpp AcquisitionStrategy.cpp ParameterDefaults.cpp comment and config hygiene",
    "style: main.cpp main_neb.cpp PotentialWrapper.h potential dispatch and fail-closed nwchem",
    "efficiency: AtomicDimer inner loops, gray-band clip, observation append; no magnitude prune",
    "efficiency: GPNEB inner L-BFGS, OIE, MMF lease; do not loosen Baker settings",
    "efficiency: GaussianProcessRegression SCG KernelInverse ObservationAcquisition copies",
];

phase("Review");
let jobs = [];
let i = 0;
while i < dims.len() {
    let n = i + 1;
    let p = "";
    p += "You are style/efficiency reviewer " + n.to_string() + " of 6 on gpr_optim.\n";
    p += "Checkout: " + root + "\n";
    p += "Read-only. Use read_file and grep. Do not build. Do not edit.\n";
    p += "Dimension: " + dims[i] + "\n";
    p += "Cite existing tickets only: gpr_optim-skrs gpr_optim-gc5a gpr_optim-fcdk gpr_optim-2gew gpr_optim-hjgb gpr_optim-dqva.\n";
    p += "Do not invent issue ids. Empty findings only after you read the named files.\n";
    p += "Return at most 8 findings as {file, issue, severity}.\n";
    jobs.push(#{
        prompt: p,
        label: "se-rev-" + n.to_string(),
        capability_mode: "read-only",
        output_schema: findings_schema,
    });
    i += 1;
}
let results = parallel(jobs);
let raw = [];
for r in results {
    if r != () && r.success && r.output.findings != () {
        for f in r.output.findings { raw.push(f); }
    }
}
log(raw.len().to_string() + " raw style/efficiency findings");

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
    if uniques.len() >= 40 {
        dropped += 1;
        continue;
    }
    seen_f[dk] = true;
    let sev = "";
    if f.severity != () && type_of(f.severity) == "string" { sev = f.severity; }
    uniques.push(#{
        key: "f" + uniques.len().to_string(),
        file: f.file,
        issue: f.issue,
        severity: sev,
    });
}
if dropped > 0 { log("dropped past 40: " + dropped.to_string()); }
if uniques.len() == 0 {
    let empty = "# gpr-style-efficiency-borda\n\nunique=0\n";
    let pth0 = write_scratch_file("gpr-style-efficiency.md", empty);
    complete(#{ path: pth0, ok: true, unique: 0, voters: 0, slate: [] });
}

let known = #{};
let keys = [];
for u in uniques {
    known[u.key] = true;
    keys.push(u.key);
}
let packed = json_encode(uniques);

phase("Order");
let vjobs = [];
let vn = 1;
while vn <= 5 {
    let vp = "";
    vp += "You are Borda voter " + vn.to_string() + " of 5 on style/efficiency fixes.\n";
    vp += "Rank keys by implement-first value. Safe mechanical style before layout rewrites.\n";
    vp += "Never rank a magnitude-prune revival. Never rank looser Baker/Hermes settings.\n";
    vp += packed + "\n";
    vp += "node_id=" + vn.to_string() + ". order is keys only. Read-only. Do not invent keys.\n";
    vjobs.push(#{
        prompt: vp,
        label: "se-borda-" + vn.to_string(),
        capability_mode: "read-only",
        output_schema: order_schema,
    });
    vn += 1;
}
let votes = parallel(vjobs);
let scores = #{};
for k in keys { scores[k] = 0; }
let seen = 0;
for v in votes {
    if v == () { continue; }
    if !v.success { continue; }
    if v.output.order == () { continue; }
    seen += 1;
    let ord = v.output.order;
    let klen = ord.len();
    let pos = 0;
    for item in ord {
        if type_of(item) == "string" && known[item] != () {
            scores[item] += (klen - pos);
        }
        pos += 1;
    }
}
let slate = [];
for k in keys { slate.push(#{ key: k, score: scores[k] }); }
let n = slate.len();
let a = 0;
while a < n {
    let b = 0;
    while b < n - 1 {
        if slate[b].score < slate[b + 1].score {
            let tmp = slate[b];
            slate[b] = slate[b + 1];
            slate[b + 1] = tmp;
        }
        b += 1;
    }
    a += 1;
}

let rpt = "# gpr-style-efficiency-borda\n\n";
rpt += "unique=" + uniques.len().to_string() + " voters=" + seen.to_string() + "\n\n";
for s in slate {
    let issue = "";
    let file = "";
    for u in uniques {
        if u.key == s.key {
            issue = u.issue;
            file = u.file;
        }
    }
    rpt += "- " + s.key + " score=" + s.score.to_string() + " " + file + " :: " + issue + "\n";
}
let pth = write_scratch_file("gpr-style-efficiency.md", rpt);
complete(#{ path: pth, ok: true, unique: uniques.len(), voters: seen, slate: slate });
