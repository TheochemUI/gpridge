#!/usr/bin/env python3

import html
import json
import os
import re
import sys
from pathlib import Path

import yaml

# -- Path setup --------------------------------------------------------------
_SOURCE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SOURCE_DIR.parents[1]
sys.path.insert(0, os.path.abspath("../../subprojects/doxyrest/sphinx"))

# -- Project information -----------------------------------------------------
project = "GPRidge"
copyright = "Copyright (c) gpridge developers"
author = "Rohit Goswami, Maxim Masterov, Satish Kamath"

# The version line of project() in meson.build is the source of the version.
_MESON = _REPO_ROOT / "meson.build"
_found = re.findall(
    r"^[ \t]*version: '([0-9]+\.[0-9]+\.[0-9]+)',[ \t]*$",
    _MESON.read_text(encoding="utf-8"),
    re.M,
)
if len(_found) != 1:
    raise SystemExit(
        f"meson.build must contain one project version line, found {_found!r}"
    )
release = _found[0]
version = ".".join(release.split(".")[:2])

_CITATION = yaml.safe_load((_REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
_SITE_DESCRIPTION = " ".join(str(_CITATION["abstract"]).split())
_META_DESCRIPTION = (
    "C++ and Python library for Gaussian-process-accelerated minimum-energy "
    "paths (GP-NEB) and first-order saddle searches (GP-dimer) on atomistic "
    "surfaces."
)


_ROHIT_ORCID = "https://orcid.org/0000-0002-2393-8056"
_ROHIT_SAME_AS = [
    "https://rgoswami.me/",
    "https://research.rgoswami.me/",
    "https://orcid.org/0000-0002-2393-8056",
    "https://github.com/HaoZeke",
    "https://scholar.google.com/citations?user=36gIdJMAAAAJ",
    "https://bsky.app/profile/rgoswami.me",
]


def _cff_person(entry: dict) -> dict:
    person: dict[str, object] = {"@type": "Person"}
    orcid = entry.get("orcid")
    if orcid == _ROHIT_ORCID:
        person["@id"] = "https://research.rgoswami.me/#person"
        person["url"] = "https://research.rgoswami.me/"
        person["identifier"] = _ROHIT_ORCID
        person["sameAs"] = list(_ROHIT_SAME_AS)
    elif orcid:
        person["@id"] = orcid
    given = entry["given-names"]
    family = entry["family-names"]
    person["givenName"] = given
    person["familyName"] = family
    person["name"] = f"{given} {family}"
    if "email" in entry:
        person["email"] = entry["email"]
    if "affiliation" in entry:
        orgs = [
            {"@type": "Organization", "name": part.strip()}
            for part in str(entry["affiliation"]).split(";")
            if part.strip()
        ]
        person["affiliation"] = orgs[0] if len(orgs) == 1 else orgs
    return person


# -- General configuration ---------------------------------------------------
extensions = [
    "doxyrest",
    "cpplexer",
    "autoapi.extension",
    "sphinx.ext.intersphinx",
    "sphinx_sitemap",
    "sphinxext.opengraph",
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"

# Strip shell prompts and Python REPL markers when a code block is copied.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

myst_heading_anchors = 3
# Math in the Markdown reference pages: $x$ and $$ ... $$, and amsmath
# environments. A space after the opening dollar is not math, so prices
# and shell prompts written in prose are left alone.
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_dmath_allow_space = False
myst_dmath_allow_digits = False
# The Python bindings document parameters in numpy style; napoleon turns
# those sections into field lists instead of definition lists.
napoleon_numpy_docstring = True
napoleon_google_docstring = False
# Read "int, optional", "default 42" and {"a", "b"} as numpy type specs
# rather than as class names, and map the compiled-module names that the
# docstrings write unqualified to their documented home in gpridge._core.
napoleon_preprocess_types = True
napoleon_type_aliases = {
    name: f"~gpridge._core.{name}"
    for name in (
        "AcquisitionType",
        "AtomsConfiguration",
        "GPModelProfile",
        "GPNEBConfig",
        "GPNEBResult",
        "NEBMode",
        "Observation",
    )
}

# Plain-language types of numpy-style docstrings, and the private base
# class that ase_active_gp selects at import time.
nitpick_ignore = [
    ("py:class", "array"),
    ("py:class", "array-like"),
    ("py:class", "callable"),
    ("py:class", "file-like"),
    ("py:class", "sequence"),
    ("py:obj", "_CALC_BASE"),
]

templates_path = ["_templates"]
exclude_patterns = [".well-known"]

# -- AutoAPI configuration (Python bindings) ---------------------------------
autoapi_dirs = ["../../python/gpridge"]
autoapi_type = "python"
autoapi_keep_files = True
# _core is the compiled nanobind extension. The docs environment never
# builds it; autoapi reads its signatures from the _core.pyi stub instead.
autoapi_ignore = ["*/tests/*"]
autoapi_options = [
    "members",
    # Most of the _core.pyi stub carries signatures without docstrings;
    # list those members too.
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eon": ("https://eondocs.org", None),
    "ase": ("https://docs.ase-lib.org", None),
}

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
html_extra_path = [
    "_extra",
    "_figures/gpridge/interactive/lj5.html",
    "_figures/gpridge/interactive/hcn.html",
    "_figures/gpridge/interactive/pt111.html",
]
html_favicon = "_static/favicon.png"
html_title = f"GPRidge {release}"
# Page-view analytics are off unless the build sets GPRIDGE_DOCS_ANALYTICS
# to the script URL, so a local, PR or fork build loads no external script.
_analytics = os.environ.get("GPRIDGE_DOCS_ANALYTICS", "")
html_js_files = [
    "reading.js",
    *(((_analytics, {"defer": "defer"}),) if _analytics else ()),
]

# Project Pages URL on the custom domain. _extra/CNAME names the same host
# so the Pages deploy keeps it; its DNS CNAME record points at
# theochemui.github.io.
html_baseurl = "https://gpridge.rgoswami.me/"

_ROBOTS_TXT = _SOURCE_DIR / "_extra" / "robots.txt"
_ROBOTS_CONTENT = _ROBOTS_TXT.read_text(encoding="utf-8")
_EXPECTED_SITEMAP = f"Sitemap: {html_baseurl.rstrip('/')}/sitemap.xml"
if _EXPECTED_SITEMAP not in _ROBOTS_CONTENT:
    raise SystemExit(
        f"{_ROBOTS_TXT} must point to {_EXPECTED_SITEMAP!r} to match html_baseurl"
    )
_EXPECTED_CONTENT_SIGNAL = "Content-Signal: search=yes, ai-input=yes, ai-train=yes"
if _EXPECTED_CONTENT_SIGNAL not in _ROBOTS_CONTENT:
    raise SystemExit(f"{_ROBOTS_TXT} must include {_EXPECTED_CONTENT_SIGNAL!r}")

_OG_IMAGE_URL = f"{html_baseurl}_static/og-image.png"
_OG_IMAGE_ALT = "GPRidge saddle-contour logo and wordmark"

ogp_site_url = html_baseurl
ogp_site_name = project
ogp_type = "website"
ogp_image = _OG_IMAGE_URL
ogp_image_alt = _OG_IMAGE_ALT
ogp_description_length = 155
ogp_enable_meta_description = True
ogp_custom_meta_tags = (
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    '<meta property="og:image:type" content="image/png" />',
    '<meta name="twitter:card" content="summary_large_image" />',
    f'<meta name="twitter:image" content="{_OG_IMAGE_URL}" />',
    f'<meta name="twitter:image:alt" content="{_OG_IMAGE_ALT}" />',
)

html_theme_options = {
    "github_url": "https://github.com/TheochemUI/gpridge",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 0,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "og_image_url": _OG_IMAGE_URL,
    "nav_links": [
        {"title": "Python API", "url": "autoapi/index"},
        {"title": "C++ API", "url": "reference/cpp_api"},
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me/software/",
                    "summary": "Software portfolio, adoption stats, and papers",
                    "external": True,
                },
                {
                    "title": "SciMap",
                    "url": "https://scimap.rgoswami.me/",
                    "summary": "Interactive research & software map",
                    "external": True,
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org/",
                    "summary": "Long-timescale atomistic kinetics and saddle searches",
                    "external": True,
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me/",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                    "external": True,
                },
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me/",
                    "summary": "Certified IEEE-754 kernels & Q16.112 Ozaki-II GEMM",
                    "external": True,
                },
                {
                    "title": "d-SEAMS",
                    "url": "https://docs.dseams.info/",
                    "summary": "Deferred structural elucidation for molecular trajectories",
                    "external": True,
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me/",
                    "summary": "Reproducible scientific Python CLI & plotting helpers",
                    "external": True,
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me/",
                    "summary": "Publication plots for NEB, surfaces, and trajectories",
                    "external": True,
                },
                {
                    "title": "anneal",
                    "url": "https://anneal.rgoswami.me/",
                    "summary": "Bound-constrained global optimization and simulated annealing in Rust",
                    "external": True,
                },
                {
                    "title": "rsx-rs",
                    "url": "https://rsx.rgoswami.me/",
                    "summary": "Exact Gram and certified statistical genetics kernels",
                    "external": True,
                },
            ],
        },
    ],
}

_PREF = _CITATION["preferred-citation"]
_ARXIV_ID = str(_PREF["url"]).rstrip("/").rsplit("/", 1)[-1]
_SOFTWARE_JSONLD = json.dumps(
    {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": project,
        "description": _SITE_DESCRIPTION,
        "url": html_baseurl,
        "codeRepository": _CITATION["repository-code"],
        "license": f"https://spdx.org/licenses/{_CITATION['license']}",
        "version": release,
        "programmingLanguage": [
            "C++",
            "C",
            "Python",
            "Fortran",
            "Rust",
            "Julia",
            "R",
        ],
        "keywords": list(_CITATION.get("keywords", [])),
        "author": [_cff_person(a) for a in _CITATION["authors"]],
        "citation": {
            "@type": "ScholarlyArticle",
            "@id": f"https://doi.org/{_PREF['doi']}",
            "identifier": f"arXiv:{_ARXIV_ID}",
            "name": _PREF["title"],
            "url": _PREF["url"],
            "sameAs": _PREF["url"],
            "datePublished": str(_PREF["date-published"]),
            "author": [_cff_person(a) for a in _PREF["authors"]],
        },
    },
    ensure_ascii=False,
    indent=2,
)

html_context = {
    "source_type": "github",
    "source_user": "TheochemUI",
    "source_repo": "gpridge",
    "source_version": "develop",
    "source_docs_path": "/docs/orgmode/",
    "software_jsonld": _SOFTWARE_JSONLD,
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/edit-this-page.html",
        "sidebars/repo-stats.html",
    ],
}

# The published URLs have no language or version prefix, and the generated
# API pages are reference listings, not entry points for a search engine.
sitemap_url_scheme = "{link}"
sitemap_excludes = ["api/*", "autoapi/*", "search.html", "genindex.html", "404.html"]

# Anonymous checks cannot see this private repository, the Pages site is
# not published yet, and several publishers refuse a link checker.
# Lychee uses the same exclusions (.lychee.toml).
linkcheck_ignore = [
    r"^http://host:port/?$",
    r"^https?://libit\.sourceforge\.net/",
    r"^https://doi\.org/",
    r"^https://gpridge\.rgoswami\.me",
    r"^https://github\.com/[Tt]heochemUI/gpridge",
    r"^https://github\.com/[Tt]heochemui/gpridge/(issues|pull|tree)/",
    r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|example\.com)",
]
linkcheck_timeout = 20
linkcheck_retries = 3
linkcheck_rate_limit_timeout = 30.0


def _plain_doxid_reference(app, env, node, contnode):
    """doxyrest links a type name to the member doxygen resolved it to, and
    for a constructor doxygen writes no anchor; render such a link as text."""
    if node.get("reftarget", "").startswith("doxid-"):
        return contnode
    return None


# Names that signatures and type hints write short or through a re-export,
# and the documented object each one is.
_PY_ALIASES = {
    "AcquisitionType": "gpridge._core.AcquisitionType",
    "AtomicDimer": "gpridge._core.AtomicDimer",
    "AtomsConfiguration": "gpridge._core.AtomsConfiguration",
    "BandEngineKind": "gpridge._core.BandEngineKind",
    "ForceFn": "gpridge._core.ForceFn",
    "GaussianProcessRegression": "gpridge._core.GaussianProcessRegression",
    "Observation": "gpridge._core.Observation",
    "OracleFn": "gpridge.ase_bridge.OracleFn",
    "PotentialWrapper": "gpridge._core.PotentialWrapper",
    "Surrogate": "gpridge.surrogate.Surrogate",
    "from_rgpot": "gpridge._core.PotentialWrapper.from_rgpot",
    "gpridge.GPNEBConfig": "gpridge._core.GPNEBConfig",
    "ase.calculators.Calculator": "ase.calculators.calculator.Calculator",
    "RgPotFn": "gpridge._core.RgPotFn",
    # Callable[..., T] renders the ellipsis as a name; the Python
    # inventory lists it as a constant, not a class.
    "Ellipsis": "Ellipsis",
}


_PUBLIC_PRIVATE_MODULES = (
    "gpridge._core",
    "gpridge._observers",
    "gpridge._api",
    "gpridge._adapters",
    "gpridge._calculator",
)


def _reexport_candidates(target):
    """gpridge.run_dimer is defined in gpridge._api."""
    head, _, name = target.rpartition(".")
    if head != "gpridge":
        return []
    return [f"{module}.{name}" for module in _PUBLIC_PRIVATE_MODULES]


def _python_alias_reference(app, env, node, contnode):
    """Resolve a short or re-exported Python name, and numpy names whose
    inventory entry is not a class (numpy.float64, numpy.typing.NDArray),
    by retrying as an any-type reference to the documented object."""
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    reexports = _reexport_candidates(target)
    if target not in _PY_ALIASES and not target.startswith("numpy.") and not reexports:
        return None
    from sphinx.ext import intersphinx

    for full in [_PY_ALIASES.get(target, target), *reexports]:
        retry = node.deepcopy()
        retry["reftarget"] = full
        retry["reftype"] = "obj"
        found = env.get_domain("py").resolve_xref(
            env, node.get("refdoc", ""), app.builder, "obj", full, retry, contnode
        )
        if found:
            return found
    retry = node.deepcopy()
    retry["reftarget"] = _PY_ALIASES.get(target, target)
    retry["reftype"] = "obj"
    return intersphinx.missing_reference(app, env, retry, contnode)


def _keep_core_module(app, what, name, obj, skip, options):
    """autoapi skips underscore modules. These hold the public API that
    gpridge/__init__.py re-exports: _core is the compiled extension typed
    by _core.pyi, _observers the observer surface every driver exposes,
    _api the run_dimer and parameter helpers, _adapters ase_potential and
    _calculator GPRCalculator."""
    if what == "module" and name in _PUBLIC_PRIVATE_MODULES:
        return False
    return None


_ORG_ROOT = Path(__file__).resolve().parents[1] / "orgmode"


def _edit_source_link(app, pagename, templatename, context, doctree):
    """Link "Edit this page" to the org source. The RST under docs/source is
    generated and git-ignored; pages without an org source (the Doxygen and
    autoapi trees) get no link."""
    if not (_ORG_ROOT / f"{pagename}.org").is_file():
        context["edit_source_link"] = lambda filename: None
        return
    base = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
    )
    context["edit_source_link"] = lambda filename: f"{base}{pagename}.org"


_OG_TAG_RE = re.compile(r'<meta property="og:(title|description)" content="([^"]*)" />')


def _augment_social_meta(app, pagename, templatename, context, doctree):
    """Ensure every HTML page has og:description, description, twitter:title,
    and twitter:description alongside sphinxext-opengraph's tags."""
    if app.builder.name == "epub" or not doctree:
        return
    metatags = context.get("metatags", "")
    found = dict(_OG_TAG_RE.findall(metatags))
    extra: list[str] = []
    escaped_default = html.escape(_META_DESCRIPTION, quote=True)
    # On the root index page, use the concise meta description rather
    # than Sphinx's field-list author line or the full CITATION.cff abstract.
    if pagename == app.config.master_doc:
        found["description"] = escaped_default
        metatags = re.sub(
            r'<meta property="og:description" content="[^"]*" />',
            f'<meta property="og:description" content="{escaped_default}" />',
            metatags,
        )
        metatags = re.sub(
            r'<meta name="description" content="[^"]*" />',
            f'<meta name="description" content="{escaped_default}" />',
            metatags,
        )
    elif "description" not in found:
        found["description"] = escaped_default
        extra.append(f'<meta property="og:description" content="{escaped_default}" />')
        if 'name="description"' not in metatags:
            extra.append(f'<meta name="description" content="{escaped_default}" />')
    title_val = found.get("title") or html.escape(
        str(context.get("title", project)), quote=True
    )
    extra.append(f'<meta name="twitter:title" content="{title_val}" />')
    extra.append(
        f'<meta name="twitter:description" content="{found["description"]}" />'
    )
    # The index is the site root. sphinxext-opengraph otherwise emits
    # /index.html, which is not the URL the sitemap publishes.
    root = html_baseurl if str(html_baseurl).endswith("/") else str(html_baseurl) + "/"
    master = getattr(app.config, "master_doc", "index")
    if pagename == master:
        public = root
        context["pageurl"] = public
        escaped_public = html.escape(public, quote=True)
        if 'property="og:url"' in metatags:
            metatags = re.sub(
                r'(<meta property="og:url" content=")[^"]*(")',
                lambda match: match.group(1) + escaped_public + match.group(2),
                metatags,
                count=1,
            )
        else:
            extra.append(f'<meta property="og:url" content="{escaped_public}" />')
        if 'rel="canonical"' in metatags:
            metatags = re.sub(
                r'(<link rel="canonical" href=")[^"]*(")',
                lambda match: match.group(1) + escaped_public + match.group(2),
                metatags,
                count=1,
            )
    context["metatags"] = metatags + "\n".join(extra) + "\n"


def _register_previews(app, env):
    """Keep each dark/light preview beside its image, including numbered duplicates."""
    if app.builder.format != "html":
        return
    pin = _SOURCE_DIR.parent / "figures.pin"
    if not pin.is_file():
        return
    rows = [
        line.strip()
        for line in pin.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    ]
    pinned = {"_figures/" + row.split()[1] for row in rows}
    for source, (_, name) in env.images.items():
        if source not in pinned or not source.endswith(".png"):
            continue
        for scheme in ("light", "dark"):
            variant = f"{source.removesuffix('.png')}-{scheme}.png"
            if variant in pinned:
                stem = name.removesuffix(".png")
                app.builder.images[variant] = f"{stem}-{scheme}.png"


def _preview_html(app, _page, _template, context, _tree):
    """Wrap paired figures in <picture> elements while preserving alt text and links."""
    body = context.get("body", "")
    if "_images/" not in body:
        return
    choices = {}
    for source, name in app.builder.images.items():
        if "_figures/" not in source or not source.endswith(
            ("-light.png", "-dark.png")
        ):
            continue
        base, suffix = name.rsplit("-", 1)
        url = context["pathto"](f"{app.builder.imagedir}/{base}.png", resource=True)
        if url in body:
            preview = url.removesuffix(".png") + "-" + suffix
            choices[url] = (suffix.removesuffix(".png"), preview)

    def picture(match):
        url = match.group(1)
        if url not in choices:
            return match[0]
        scheme, variant = choices[url]
        return (
            f'<picture><source data-scheme="{scheme}" '
            f'media="(prefers-color-scheme: {scheme})" srcset="{variant}">'
            f"{match[0]}</picture>"
        )

    body = re.sub(r'<img\b[^>]*?\ssrc="([^"]+)"[^>]*>', picture, body)
    for url, (scheme, variant) in choices.items():
        body = body.replace(
            f'poster="{url}"',
            f'poster="{url}" data-scheme="{scheme}" data-preview="{variant}"',
        )
    context["body"] = body


def _write_site_index(app, exception):
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import gen_llms_txt

    gen_llms_txt.generate_from_sphinx(app)


def _publish_well_known(app, exception):
    """Copy .well-known discovery assets and .nojekyll into the HTML output."""
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    import shutil
    from pathlib import Path as _Path

    src_dir = _Path(app.confdir) / "_extra" / ".well-known"
    out_dir = _Path(app.outdir)
    if src_dir.is_dir():
        shutil.copytree(src_dir, out_dir / ".well-known", dirs_exist_ok=True)
    (out_dir / ".nojekyll").touch()


def setup(app):
    app.connect("env-updated", _register_previews)
    app.connect("html-page-context", _preview_html)
    app.connect("html-page-context", _augment_social_meta, priority=600)
    app.connect("html-page-context", _edit_source_link, priority=900)
    app.connect("missing-reference", _plain_doxid_reference)
    app.connect("missing-reference", _python_alias_reference)
    app.connect("autoapi-skip-member", _keep_core_module)
    app.connect("build-finished", _write_site_index)
    app.connect("build-finished", _publish_well_known)
