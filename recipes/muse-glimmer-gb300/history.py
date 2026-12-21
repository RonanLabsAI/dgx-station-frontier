"""Adapted synthetic regressions and repaired controls. Each request sees only one version."""

from pilot import REVIEW

# Each pair contains the buggy expression first. No IDs or commit metadata go to the model.
PAIRS = {
    "manifest": (
        (
            "manifest always has title and at least one of line and lane. Copy title and "
            "every present line/lane key into a new dict, without inventing keys.\n"
            "def export(manifest):\n    return {'title': manifest['title'], %s}"
        ),
        "'lane': manifest['lane']",
        (
            "**({'lane': manifest['lane']} if 'lane' in manifest else {}), "
            "**({'line': manifest['line']} if 'line' in manifest else {})"
        ),
    ),
    "context": (
        (
            "Given lowercase ASCII prose, match kernel, kernels, gpu and gpus as whole "
            "words and the literal substring llama.cpp. No other matches.\n"
            "import re\ndef matches(text): return bool(re.search(%s, text))"
        ),
        r"r'\\bkernels?\\b|\\bgpus?\\b|llama\\.cpp'",
        r"r'\bkernels?\b|\bgpus?\b|llama\.cpp'",
    ),
    "budget": (
        (
            "d and day are datetime.date values. Weekly runs share a budget within one "
            "ISO week including across Gregorian New Year. Other jobs reset daily.\n"
            "def same_window(job, d, day): return %s"
        ),
        "d == day",
        "d.isocalendar()[:2] == day.isocalendar()[:2] if job == 'weekly' else d == day",
    ),
    "momentum": (
        (
            "Normalize likes using log10(1+likes)/3. Use zero for missing, null, or "
            "negative values. Input is a dict of small integers or None.\n"
            "import math\ndef score(m): return math.log10(1 + %s) / 3"
        ),
        "m.get('likes', 0)",
        "max(0, m.get('likes') or 0)",
    ),
    "host": (
        (
            "For syntactically valid lowercase DNS names without a trailing dot, return "
            "True exactly for arxiv.org and its subdomains.\n"
            "def belongs(host): return %s"
        ),
        "host.endswith('arxiv.org')",
        "host == 'arxiv.org' or host.endswith('.arxiv.org')",
    ),
    "published": (
        (
            "Keep the newest known publication date across duplicate results. Fields "
            "are either None or timezone-aware UTC datetimes. Update rep in place.\n"
            "def merge(rep, s):\n"
            "    if s.published and (rep.published is None or s.published %s rep.published):\n"
            "        rep.published = s.published"
        ),
        "<",
        ">",
    ),
}

CASES = {
    f"{key}-{label}": REVIEW + (template % versions[index])
    for label, index in (("before", 0), ("after", 1))
    for key, (template, *versions) in PAIRS.items()
}
