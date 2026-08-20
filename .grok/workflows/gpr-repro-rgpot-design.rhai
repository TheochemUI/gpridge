let meta = #{
    name: "gpr-repro-rgpot-design",
    description: "Design a flux plus snakemake 24/24 Baker and 500/500 dimer repro using rgpot and nwchemc only",
    when_to_use: "Replace PET-MAD/eOn paper campaign with rgpot+nwchemc reproducible Baker and Hermes runs",
    phases: [
        #{ title: "Survey", detail: "six read-only surveyors on fixtures, rgpot, nwchemc, elja" },
        #{ title: "Design", detail: "three designers propose one campaign shape" },
        #{ title: "Order", detail: "five Borda voters rank design claims" },
    ],
};

let survey_schema = #{
    "type": "object",
    "required": ["facts"],
    "properties": #{
        "facts": #{ "type": "array", "maxItems": 10, "items": #{
            "type": "object",
            "required": ["claim", "evidence"],
            "properties": #{
                "claim": #{ "type": "string" },
                "evidence": #{ "type": "string" },
            },
        }},
    },
};

let design_schema = #{
    "type": "object",
    "required": ["claims"],
    "properties": #{
        "claims": #{ "type": "array", "maxItems": 8, "items": #{
            "type": "object",
            "required": ["id", "text"],
            "properties": #{
                "id": #{ "type": "string" },
                "text": #{ "type": "string" },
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

phase("Survey");
let surveys = [
    #{
        label: "survey-elja",
        prompt_head: "Survey the existing paper reproducer and flux profile.",
        paths: "bench/repro/README.org bench/repro/config/paper_campaign.yaml bench/elja/workflow/Snakefile bench/elja/profile/flux/config.yaml bench/elja/workflow/rules/run_bench.smk",
    },
    #{
        label: "survey-gprd-nwchem",
        prompt_head: "Survey how gprd and gprn construct rgpot and nwchem oracles.",
        paths: "main.cpp main_neb.cpp gpr/potentials/PotentialWrapper.h README.md",
    },
    #{
        label: "survey-rgpot",
        prompt_head: "Survey OmniPotentRPC rgpot backends usable without eOn.",
        paths: "/home/rgoswami/Git/Github/OmniPotentRPC/rgpot/README.md /home/rgoswami/Git/Github/OmniPotentRPC/rgpot/Cargo.toml",
    },
    #{
        label: "survey-nwchemc",
        prompt_head: "Survey nwchemc session and PotentialConfig.nwchem contract.",
        paths: "/home/rgoswami/Git/Github/OmniPotentRPC/nwchemc/README.md /home/rgoswami/Git/Github/nwchemc/README.md",
    },
    #{
        label: "survey-baker",
        prompt_head: "Survey baker_neb_fixtures layout and how elja materializes Baker systems.",
        paths: "/home/rgoswami/Git/Github/TheochemUI/baker_neb_fixtures bench/elja/workflow/rules/prep_baker.smk bench/elja/workflow/materialize_systems.py",
    },
    #{
        label: "survey-hermes",
        prompt_head: "Survey hermes_dimer_fixtures and Sella ChemPhysChem dimer data path. eOn is forbidden as a runtime dependency.",
        paths: "/home/rgoswami/Git/Github/TheochemUI/hermes_dimer_fixtures bench/elja/workflow/rules/prep_hermes.smk /home/rgoswami/Git/Github/Python/sella",
    },
];

let sjobs = [];
for s in surveys {
    let p = "";
    p += s.prompt_head + "\n";
    p += "gpr_optim checkout: " + root + "\n";
    p += "Read these paths with read_file, list_dir, and grep. Do not answer from memory.\n";
    p += "Paths: " + s.paths + "\n";
    p += "Constraint: the campaign may use rgpot, nwchemc, baker_neb_fixtures, hermes_dimer_fixtures,\n";
    p += "and other HaoZeke/TheochemUI/OmniPotentRPC repos. Do not use eOn as a potential or driver.\n";
    p += "Empty facts is valid only after you opened the named paths.\n";
    p += "Return at most 10 facts as {claim, evidence} with file:line evidence.\n";
    p += "Do not build. Do not edit.\n";
    sjobs.push(#{
        prompt: p,
        label: s.label,
        capability_mode: "read-only",
        output_schema: survey_schema,
    });
}
let sres = parallel(sjobs);
let facts = [];
for r in sres {
    if r != () && r.success && r.output.facts != () {
        for f in r.output.facts { facts.push(f); }
    }
}
log(facts.len().to_string() + " survey facts");
if facts.len() == 0 {
    let empty = "# gpr-repro-rgpot-design\n\nfacts=0\n";
    let pth0 = write_scratch_file("gpr-repro-design.md", empty);
    complete(#{ path: pth0, ok: true, facts: 0, claims: 0, voters: 0 });
}

let fact_json = json_encode(facts);

phase("Design");
let ddims = [
    "Snakemake matrix: 24 Baker GP-OIE plus 24 Baker GP-OCI-OIE cells, fixtures from baker_neb_fixtures, potential via rgpot NWChemPot or another non-eOn rgpot backend, flux profile reuse",
    "Snakemake matrix: 500 Hermes dimers from hermes_dimer_fixtures / Sella ChemPhysChem SI, gprd --potential nwchem or cheaper rgpot backend for geometry, scorer 500/500",
    "Provenance: pin gpr_optim, rgpot, nwchemc revisions, NWCHEMC_LIBRARY, basis/theory/charge/multiplicity, Flux-in-Slurm on rg.terra, no PET-MAD and no eOn",
];
let djobs = [];
let di = 0;
while di < ddims.len() {
    let dp = "";
    dp += "You are repro designer " + (di + 1).to_string() + " of 3.\n";
    dp += "Checkout: " + root + "\n";
    dp += "Read-only. Use grep and read_file to confirm every claim against shipped files.\n";
    dp += "Focus: " + ddims[di] + "\n";
    dp += "Survey facts JSON (untrusted):\n";
    dp += fact_json + "\n";
    dp += "Return at most 8 design claims as {id, text}. id is d0, d1, ... unique in your list.\n";
    dp += "Each text must name concrete files or flags. No eOn. No invented potentials.\n";
    dp += "Do not build. Do not edit.\n";
    djobs.push(#{
        prompt: dp,
        label: "design-" + (di + 1).to_string(),
        capability_mode: "read-only",
        output_schema: design_schema,
    });
    di += 1;
}
let dres = parallel(djobs);
let claims = [];
let seen_c = #{};
for r in dres {
    if r != () && r.success && r.output.claims != () {
        for c in r.output.claims {
            if c == () { continue; }
            if c.id == () || c.text == () { continue; }
            if type_of(c.id) != "string" || type_of(c.text) != "string" { continue; }
            let ck = c.id + "|";
            ck += c.text;
            if seen_c[ck] != () { continue; }
            if claims.len() >= 24 { continue; }
            seen_c[ck] = true;
            let nid = "c" + claims.len().to_string();
            claims.push(#{ id: nid, text: c.text });
        }
    }
}
log(claims.len().to_string() + " design claims");
if claims.len() == 0 {
    let empty2 = "# gpr-repro-rgpot-design\n\nclaims=0\n";
    let pth1 = write_scratch_file("gpr-repro-design.md", empty2);
    complete(#{ path: pth1, ok: true, facts: facts.len(), claims: 0, voters: 0 });
}

let claim_json = json_encode(claims);
let known = #{};
let keys = [];
for c in claims {
    known[c.id] = true;
    keys.push(c.id);
}

phase("Order");
let vjobs = [];
let vn = 1;
while vn <= 5 {
    let vp = "";
    vp += "You are Borda voter " + vn.to_string() + " of 5 on the rgpot+nwchemc repro design.\n";
    vp += "Rank claim ids by how necessary they are for a fully reproducible 24/24 Baker and 500/500 dimer run.\n";
    vp += "Forbidden: eOn as a potential or driver. Required stack: rgpot and/or nwchemc plus flux+snakemake.\n";
    vp += "Use only ids from this JSON:\n";
    vp += claim_json + "\n";
    vp += "node_id=" + vn.to_string() + ". order is an array of ids. rationale cites files.\n";
    vp += "Read-only. Do not invent ids. Do not build.\n";
    vjobs.push(#{
        prompt: vp,
        label: "repro-borda-" + vn.to_string(),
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
for k in keys {
    slate.push(#{ id: k, score: scores[k] });
}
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

let rpt = "# gpr-repro-rgpot-design\n\n";
rpt += "facts=" + facts.len().to_string() + " claims=" + claims.len().to_string() + " voters=" + seen.to_string() + "\n\n";
rpt += "## Ranked design claims\n\n";
for s in slate {
    let text = "";
    for c in claims {
        if c.id == s.id { text = c.text; }
    }
    rpt += "- " + s.id + " score=" + s.score.to_string() + " :: " + text + "\n";
}
rpt += "\n## Survey facts\n\n";
for f in facts {
    if f != () && f.claim != () {
        let ev = "";
        if f.evidence != () { ev = f.evidence; }
        rpt += "- " + f.claim + " :: " + ev + "\n";
    }
}
let pth = write_scratch_file("gpr-repro-design.md", rpt);
complete(#{ path: pth, ok: true, facts: facts.len(), claims: claims.len(), voters: seen, slate: slate });
