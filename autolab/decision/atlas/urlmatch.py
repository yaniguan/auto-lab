"""Canonical URL normalization, provenance slug extraction, and O(1) prefix matching for L5 gating.

Normalizes equivalent upstream URLs across GitHub, Hugging Face (`huggingface.co`, `hf.co`,
`datasets-server.huggingface.co`, `/api/datasets/...`), `raw.githubusercontent.com`, arXiv
(`/abs/`, `/pdf/`, `/html/`, `.pdf`, version suffixes `vN`), and `doi.org` so held-out
`eval_only` benchmarks and restricted corpora cannot bypass training gates via URL aliases.
"""

from __future__ import annotations

import functools
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any, Iterable

_ARXIV_NEW_ID_RE = re.compile(r"^([0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?$", re.IGNORECASE)
_ARXIV_OLD_ID_RE = re.compile(
    r"^([a-z\-]+(?:\.[a-z]{2})?/[0-9]{7})(?:v[0-9]+)?$",
    re.IGNORECASE,
)
_ARXIV_DOI_RE = re.compile(
    r"^(10\.48550/arxiv\.[0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?$",
    re.IGNORECASE,
)
_SIMPLE_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*$")
_CTL_OR_SPACE_RE = re.compile(r"[\x00-\x20]")
_NETLOC_SPECIAL_RE = re.compile(r"[:@\[\]]")
_BARE_DOI_RE = re.compile(r"^10\.[0-9]{4,9}/\S+$", re.IGNORECASE)

CROSS_REF_LINK_LABELS: frozenset[str] = frozenset({"lab-rehearsal", "lab-verify", "Studio"})


@dataclass(frozen=True, slots=True)
class ProvenanceSlugs:
    """Normalized upstream provenance identifiers extracted from a URL, DOI, arXiv ID, or HF slug."""

    canonical_url: str
    scheme: str
    host: str
    github_repo: str | None = None
    hf_dataset_slug: str | None = None
    hf_repo_slug: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None


@dataclass(frozen=True, slots=True)
class CompiledUrlPrefixIndex:
    """O(1) host-gated path-boundary lookup table equivalent to sorted `url_prefixes` scanning."""

    prefix_to_entries: dict[str, tuple[dict[str, Any], ...]]
    known_scheme_hosts: frozenset[str]
    url_prefixes: tuple[tuple[str, dict[str, Any]], ...]
    doi_to_entries: dict[str, tuple[dict[str, Any], ...]]
    arxiv_to_entries: dict[str, tuple[dict[str, Any], ...]]
    hf_slug_to_entries: dict[str, tuple[dict[str, Any], ...]]
    github_repo_to_entries: dict[str, tuple[dict[str, Any], ...]]

    def match_canonical(self, norm_target: str) -> list[dict[str, Any]]:
        """Match an already-canonicalized URL in O(path_depth) dict lookups with 100% prefix parity."""
        if not norm_target:
            return []
        scheme_sep = norm_target.find("://")
        if scheme_sep == -1:
            return []
        host_end = norm_target.find("/", scheme_sep + 3)
        scheme_host = norm_target if host_end == -1 else norm_target[:host_end]
        if scheme_host not in self.known_scheme_hosts:
            return []

        p_map = self.prefix_to_entries
        matched: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        exact = p_map.get(norm_target)
        if exact is not None:
            for entry in exact:
                eid = entry["id"]
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    matched.append(entry)

        if host_end != -1:
            pos = norm_target.rfind("/")
            while pos >= host_end:
                hit = p_map.get(norm_target[:pos])
                if hit is not None:
                    for entry in hit:
                        eid = entry["id"]
                        if eid not in seen_ids:
                            seen_ids.add(eid)
                            matched.append(entry)
                if pos == host_end:
                    break
                pos = norm_target.rfind("/", 0, pos)

        return matched

    def match_url(self, url: str) -> list[dict[str, Any]]:
        """Canonicalize `url` and return deduplicated matching catalog entries longest-prefix-first."""
        return self.match_canonical(canonicalize_url_for_match(url))


def _strip_git_suffix(segment: str) -> str:
    if segment.endswith(".git") and len(segment) > 4:
        return segment[:-4]
    if segment.lower().endswith(".git") and len(segment) > 4:
        return segment[:-4]
    return segment


def _split_unquoted_segments(path: str) -> list[str]:
    if not path:
        return []
    if "%" not in path:
        return [seg for seg in path.split("/") if seg]
    segments: list[str] = []
    for raw_seg in path.split("/"):
        if not raw_seg:
            continue
        unquoted = urllib.parse.unquote(raw_seg)
        for sub in unquoted.split("/"):
            if sub:
                segments.append(sub)
    return segments


def _canonicalize_url_core(raw: str) -> str:
    scheme = ""
    host = ""
    path = ""
    query = ""

    if raw.startswith("https://") and _CTL_OR_SPACE_RE.search(raw) is None:
        rest = raw[8:]
        if "?" not in rest and "#" not in rest:
            slash_pos = rest.find("/")
            netloc = rest if slash_pos == -1 else rest[:slash_pos]
            if (
                netloc
                and ":" not in netloc
                and "@" not in netloc
                and "[" not in netloc
                and "]" not in netloc
            ):
                scheme = "https"
                host = netloc.lower().rstrip(".")
                path = "" if slash_pos == -1 else rest[slash_pos:]
    else:
        sep_idx = raw.find("://")
        if sep_idx > 0 and _CTL_OR_SPACE_RE.search(raw) is None:
            scheme_cand = raw[:sep_idx]
            if scheme_cand.isascii() and _SIMPLE_SCHEME_RE.match(scheme_cand):
                rest = raw[sep_idx + 3 :]
                if "?" not in rest and "#" not in rest:
                    slash_pos = rest.find("/")
                    netloc = rest if slash_pos == -1 else rest[:slash_pos]
                    if netloc and _NETLOC_SPECIAL_RE.search(netloc) is None:
                        scheme = scheme_cand.lower()
                        host = netloc.lower().rstrip(".")
                        path = "" if slash_pos == -1 else rest[slash_pos:]

    if not scheme or not host:
        parsed = urllib.parse.urlsplit(raw)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not scheme or not host:
            return ""
        path = parsed.path
        query = parsed.query

    if host.startswith("www."):
        host = host[4:]

    if host == "hf.co":
        host = "huggingface.co"
    elif host == "export.arxiv.org":
        host = "arxiv.org"
    elif host == "dx.doi.org":
        host = "doi.org"

    if host == "datasets-server.huggingface.co":
        if query:
            qs = urllib.parse.parse_qs(query)
            ds_vals = qs.get("dataset") or []
            if ds_vals and ds_vals[0].strip():
                ds_segs = _split_unquoted_segments(ds_vals[0].strip())
                if len(ds_segs) >= 2:
                    owner = ds_segs[0].lower()
                    name = _strip_git_suffix(ds_segs[1].lower())
                    return f"{scheme}://huggingface.co/datasets/{owner}/{name}"
                if len(ds_segs) == 1:
                    name = _strip_git_suffix(ds_segs[0].lower())
                    return f"{scheme}://huggingface.co/datasets/{name}"

    segments = _split_unquoted_segments(path)

    if host in ("raw.githubusercontent.com", "codeload.github.com") and len(segments) >= 2:
        owner = segments[0].lower()
        repo = _strip_git_suffix(segments[1].lower())
        return f"{scheme}://github.com/{owner}/{repo}"

    if host == "github.com":
        if len(segments) >= 2:
            owner = segments[0].lower()
            repo = _strip_git_suffix(segments[1].lower())
            tail = "/".join(segments[2:])
            base = f"{scheme}://github.com/{owner}/{repo}"
            return f"{base}/{tail}" if tail else base
        if len(segments) == 1:
            return f"{scheme}://github.com/{_strip_git_suffix(segments[0].lower())}"
        return f"{scheme}://github.com"

    if host == "huggingface.co":
        if len(segments) >= 3 and segments[0].lower() == "api":
            kind = segments[1].lower()
            if kind == "datasets":
                if len(segments) >= 4:
                    owner = segments[2].lower()
                    name = _strip_git_suffix(segments[3].lower())
                    return f"{scheme}://huggingface.co/datasets/{owner}/{name}"
                name = _strip_git_suffix(segments[2].lower())
                return f"{scheme}://huggingface.co/datasets/{name}"
            if kind == "spaces" and len(segments) >= 4:
                owner = segments[2].lower()
                name = _strip_git_suffix(segments[3].lower())
                return f"{scheme}://huggingface.co/spaces/{owner}/{name}"
            if kind == "models" and len(segments) >= 4:
                owner = segments[2].lower()
                name = _strip_git_suffix(segments[3].lower())
                return f"{scheme}://huggingface.co/{owner}/{name}"

        if segments and segments[0].lower() in ("datasets", "spaces"):
            prefix_kind = segments[0].lower()
            if len(segments) >= 3:
                owner = segments[1].lower()
                name = _strip_git_suffix(segments[2].lower())
                tail = "/".join(segments[3:])
                base = f"{scheme}://huggingface.co/{prefix_kind}/{owner}/{name}"
                return f"{base}/{tail}" if tail else base
            if len(segments) == 2:
                name = _strip_git_suffix(segments[1].lower())
                return f"{scheme}://huggingface.co/{prefix_kind}/{name}"
            return f"{scheme}://huggingface.co/{prefix_kind}"

        if len(segments) >= 2:
            owner = segments[0].lower()
            name = _strip_git_suffix(segments[1].lower())
            tail = "/".join(segments[2:])
            base = f"{scheme}://huggingface.co/{owner}/{name}"
            return f"{base}/{tail}" if tail else base
        if len(segments) == 1:
            return f"{scheme}://huggingface.co/{_strip_git_suffix(segments[0].lower())}"
        return f"{scheme}://huggingface.co"

    if host == "arxiv.org" and len(segments) >= 2:
        kind = segments[0].lower()
        if kind in ("abs", "pdf", "html", "e-print", "src"):
            rest_id = "/".join(segments[1:])
            if rest_id.lower().endswith(".pdf"):
                rest_id = rest_id[:-4]
            m_new = _ARXIV_NEW_ID_RE.match(rest_id)
            if m_new:
                return f"{scheme}://arxiv.org/abs/{m_new.group(1).lower()}"
            m_old = _ARXIV_OLD_ID_RE.match(rest_id)
            if m_old:
                return f"{scheme}://arxiv.org/abs/{m_old.group(1).lower()}"

    if host == "doi.org" and segments:
        doi_joined = "/".join(segments).lower()
        if doi_joined.startswith("10.48550/"):
            m_arxiv_doi = _ARXIV_DOI_RE.match(doi_joined)
            if m_arxiv_doi:
                return f"{scheme}://doi.org/{m_arxiv_doi.group(1).lower()}"
        return f"{scheme}://doi.org/{doi_joined}"

    norm_path = path.rstrip("/")
    return f"{scheme}://{host}{norm_path}"


@functools.lru_cache(maxsize=16384)
def _canonicalize_url_cached(raw: str) -> str:
    return _canonicalize_url_core(raw)


def canonicalize_url_for_match(url: str) -> str:
    """Canonicalize an external URL into a normalized `<scheme>://<host><path>` prefix key.

    Rules:
    - Lower-case scheme and host, drop trailing `.` and leading `www.`, and map `hf.co` ->
      `huggingface.co`, `export.arxiv.org` -> `arxiv.org`, `dx.doi.org` -> `doi.org`.
    - Map `raw.githubusercontent.com/<owner>/<repo>/...` and
      `codeload.github.com/<owner>/<repo>/...` -> `<scheme>://github.com/<owner>/<repo>`.
    - On `github.com` and `huggingface.co`, lower-case `<owner>/<repo>` (and
      `datasets/<owner>/<name>` / `spaces/<owner>/<name>`) segments and strip `.git`.
    - Map `huggingface.co/api/datasets/<id>/...` and
      `datasets-server.huggingface.co/...?dataset=<id>` ->
      `<scheme>://huggingface.co/datasets/<id>`.
    - Map arXiv `/pdf/<id>(.pdf)`, `/abs/<id>vN`, `/pdf/<id>vN(.pdf)`, `/html/<id>(vN)` ->
      `<scheme>://arxiv.org/abs/<id>`.
    """
    if not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""
    return _canonicalize_url_cached(raw)


@functools.lru_cache(maxsize=8192)
def _extract_slugs_cached(raw: str) -> ProvenanceSlugs:
    low = raw.lower()
    if low.startswith("arxiv:"):
        cand = raw[6:].strip()
        if cand.lower().endswith(".pdf"):
            cand = cand[:-4]
        norm = canonicalize_url_for_match(f"https://arxiv.org/abs/{cand}")
    elif low.startswith("doi:"):
        norm = canonicalize_url_for_match(f"https://doi.org/{raw[4:].strip()}")
    elif low.startswith("hf://"):
        norm = canonicalize_url_for_match(f"https://huggingface.co/{raw[5:].lstrip('/')}")
    elif "://" not in raw and _BARE_DOI_RE.match(raw):
        norm = canonicalize_url_for_match(f"https://doi.org/{raw}")
    elif "://" not in raw and (_ARXIV_NEW_ID_RE.match(raw) or _ARXIV_OLD_ID_RE.match(raw)):
        norm = canonicalize_url_for_match(f"https://arxiv.org/abs/{raw}")
    else:
        norm = canonicalize_url_for_match(raw)

    if not norm:
        return ProvenanceSlugs(canonical_url="", scheme="", host="")

    scheme_sep = norm.find("://")
    scheme = norm[:scheme_sep]
    rest = norm[scheme_sep + 3 :]
    slash_idx = rest.find("/")
    host = rest if slash_idx == -1 else rest[:slash_idx]
    path = "" if slash_idx == -1 else rest[slash_idx + 1 :]
    segs = [s for s in path.split("/") if s]

    gh_repo: str | None = None
    hf_ds: str | None = None
    hf_repo: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None

    if host == "github.com" and len(segs) >= 2:
        gh_repo = f"{segs[0]}/{segs[1]}"
    elif host == "huggingface.co":
        if len(segs) >= 3 and segs[0] == "datasets":
            hf_ds = f"{segs[1]}/{segs[2]}"
            hf_repo = hf_ds
        elif len(segs) == 2 and segs[0] == "datasets":
            hf_ds = segs[1]
            hf_repo = hf_ds
        elif len(segs) >= 3 and segs[0] == "spaces":
            hf_repo = f"spaces/{segs[1]}/{segs[2]}"
        elif len(segs) >= 2 and segs[0] not in ("datasets", "spaces"):
            hf_repo = f"{segs[0]}/{segs[1]}"
    elif host == "arxiv.org" and len(segs) >= 2 and segs[0] == "abs":
        arxiv_id = "/".join(segs[1:])
        doi = f"10.48550/arxiv.{arxiv_id}" if _ARXIV_NEW_ID_RE.match(arxiv_id) else None
    elif host == "doi.org" and segs:
        doi = "/".join(segs)
        if doi.startswith("10.48550/arxiv."):
            arxiv_id = doi[len("10.48550/arxiv.") :]

    return ProvenanceSlugs(
        canonical_url=norm,
        scheme=scheme,
        host=host,
        github_repo=gh_repo,
        hf_dataset_slug=hf_ds,
        hf_repo_slug=hf_repo,
        arxiv_id=arxiv_id,
        doi=doi,
    )


def extract_provenance_slugs(url_or_ref: str) -> ProvenanceSlugs:
    """Extract canonical URL, GitHub `<owner>/<repo>`, HF slug, arXiv base ID, and DOI."""
    if not isinstance(url_or_ref, str):
        return ProvenanceSlugs(canonical_url="", scheme="", host="")
    raw = url_or_ref.strip()
    if not raw:
        return ProvenanceSlugs(canonical_url="", scheme="", host="")
    return _extract_slugs_cached(raw)


def build_entry_url_prefixes(
    entries: Iterable[dict[str, Any]],
    *,
    cross_ref_labels: frozenset[str] = CROSS_REF_LINK_LABELS,
) -> list[tuple[str, dict[str, Any]]]:
    """Build canonicalized `(prefix, entry)` pairs sorted longest-prefix-first."""
    url_prefixes: list[tuple[str, dict[str, Any]]] = []
    for entry in entries:
        candidates: list[str] = []
        for link in entry.get("links") or []:
            if link.get("label") in cross_ref_labels:
                continue
            candidates.append(canonicalize_url_for_match(link["url"]))
        hf_id = entry.get("huggingface_id")
        if isinstance(hf_id, str) and hf_id.strip():
            candidates.append(canonicalize_url_for_match(f"https://huggingface.co/datasets/{hf_id}"))
            candidates.append(canonicalize_url_for_match(f"https://huggingface.co/{hf_id}"))
        doi = entry.get("doi")
        if isinstance(doi, str) and doi.strip():
            candidates.append(canonicalize_url_for_match(f"https://doi.org/{doi}"))

        seen_norm: set[str] = set()
        for norm_u in candidates:
            if norm_u and norm_u not in seen_norm:
                seen_norm.add(norm_u)
                url_prefixes.append((norm_u, entry))

    url_prefixes.sort(key=lambda item: len(item[0]), reverse=True)
    return url_prefixes


def _append_unique_entry(
    mapping: dict[str, list[dict[str, Any]]],
    key: str,
    entry: dict[str, Any],
) -> None:
    bucket = mapping.setdefault(key, [])
    eid = entry["id"]
    if not any(existing["id"] == eid for existing in bucket):
        bucket.append(entry)


def compile_url_prefix_index(
    entries: Iterable[dict[str, Any]],
    *,
    cross_ref_labels: frozenset[str] = CROSS_REF_LINK_LABELS,
) -> CompiledUrlPrefixIndex:
    """Compile catalog entries into an O(1) canonical prefix & provenance slug index."""
    entry_list = list(entries)
    url_prefixes = build_entry_url_prefixes(entry_list, cross_ref_labels=cross_ref_labels)

    prefix_lists: dict[str, list[dict[str, Any]]] = {}
    known_hosts: set[str] = set()
    doi_lists: dict[str, list[dict[str, Any]]] = {}
    arxiv_lists: dict[str, list[dict[str, Any]]] = {}
    hf_lists: dict[str, list[dict[str, Any]]] = {}
    gh_lists: dict[str, list[dict[str, Any]]] = {}

    for prefix, entry in url_prefixes:
        _append_unique_entry(prefix_lists, prefix, entry)
        scheme_sep = prefix.find("://")
        if scheme_sep != -1:
            host_end = prefix.find("/", scheme_sep + 3)
            known_hosts.add(prefix if host_end == -1 else prefix[:host_end])

        slugs = extract_provenance_slugs(prefix)
        if slugs.doi:
            _append_unique_entry(doi_lists, slugs.doi, entry)
        if slugs.arxiv_id:
            _append_unique_entry(arxiv_lists, slugs.arxiv_id, entry)
        if slugs.hf_dataset_slug:
            _append_unique_entry(hf_lists, slugs.hf_dataset_slug, entry)
        elif slugs.hf_repo_slug:
            _append_unique_entry(hf_lists, slugs.hf_repo_slug, entry)
        if slugs.github_repo:
            _append_unique_entry(gh_lists, slugs.github_repo, entry)

    return CompiledUrlPrefixIndex(
        prefix_to_entries={k: tuple(v) for k, v in prefix_lists.items()},
        known_scheme_hosts=frozenset(known_hosts),
        url_prefixes=tuple(url_prefixes),
        doi_to_entries={k: tuple(v) for k, v in doi_lists.items()},
        arxiv_to_entries={k: tuple(v) for k, v in arxiv_lists.items()},
        hf_slug_to_entries={k: tuple(v) for k, v in hf_lists.items()},
        github_repo_to_entries={k: tuple(v) for k, v in gh_lists.items()},
    )


def match_url_prefixes(
    url: str,
    url_prefixes: CompiledUrlPrefixIndex | Iterable[tuple[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Return deduplicated catalog entries matching `url` under canonical prefix matching."""
    if isinstance(url_prefixes, CompiledUrlPrefixIndex):
        return url_prefixes.match_url(url)
    norm_target = canonicalize_url_for_match(url)
    if not norm_target:
        return []
    matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for prefix, entry in url_prefixes:
        if norm_target == prefix or norm_target.startswith(prefix + "/"):
            eid = entry["id"]
            if eid not in seen_ids:
                seen_ids.add(eid)
                matched.append(entry)
    return matched
