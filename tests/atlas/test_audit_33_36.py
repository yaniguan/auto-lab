"""Regression and differential test suite for external audit Issues #33, #34, #35, and #36."""

from __future__ import annotations

import copy
from typing import Any, Callable

import jsonschema
import pytest

from autolab.decision.atlas.catalog import (
    load_catalog,
    load_schema,
    validate_catalog,
)


def _build_eval_only_url_variants() -> list[tuple[str, str, str]]:
    """Generate equivalent URL variants across every eval_only catalog entry."""
    catalog = load_catalog()
    cases: list[tuple[str, str, str]] = []
    for entry in catalog["entries"]:
        if entry["allowed_purposes"] != ["eval_only"]:
            continue
        eid = entry["id"]
        for link in entry["links"]:
            if link["label"] in ("lab-rehearsal", "lab-verify", "Studio"):
                continue
            url = link["url"]
            if "github.com/" in url:
                parts = url.rstrip("/").split("github.com/", 1)[1].split("/")
                if len(parts) >= 2:
                    owner, repo = parts[0], parts[1]
                    cases.extend(
                        [
                            (eid, "gh_git_suffix", f"https://github.com/{owner}/{repo}.git"),
                            (eid, "gh_lower_path", f"https://github.com/{owner.lower()}/{repo.lower()}"),
                            (eid, "gh_upper_path", f"https://github.com/{owner.upper()}/{repo.upper()}"),
                            (eid, "gh_www_host", f"https://www.github.com/{owner}/{repo}"),
                            (
                                eid,
                                "gh_raw_readme",
                                f"https://raw.githubusercontent.com/{owner}/{repo}/main/README.md",
                            ),
                        ]
                    )
            elif "huggingface.co/datasets/" in url:
                ds_id = url.rstrip("/").split("huggingface.co/datasets/", 1)[1]
                cases.extend(
                    [
                        (eid, "hf_git_suffix", f"https://huggingface.co/datasets/{ds_id}.git"),
                        (eid, "hf_lower_path", f"https://huggingface.co/datasets/{ds_id.lower()}"),
                        (eid, "hf_upper_path", f"https://huggingface.co/datasets/{ds_id.upper()}"),
                        (eid, "hf_www_host", f"https://www.huggingface.co/datasets/{ds_id}"),
                        (eid, "hf_short_domain", f"https://hf.co/datasets/{ds_id.lower()}"),
                        (
                            eid,
                            "hf_api_datasets",
                            f"https://huggingface.co/api/datasets/{ds_id.lower()}/parquet",
                        ),
                        (
                            eid,
                            "hf_datasets_server",
                            f"https://datasets-server.huggingface.co/rows?dataset={ds_id.lower()}&config=default&split=test",
                        ),
                    ]
                )
            elif "arxiv.org/abs/" in url:
                arxiv_id = url.rstrip("/").split("arxiv.org/abs/", 1)[1]
                cases.extend(
                    [
                        (eid, "arxiv_www", f"https://www.arxiv.org/abs/{arxiv_id}"),
                        (eid, "arxiv_abs_v1", f"https://arxiv.org/abs/{arxiv_id}v1"),
                        (eid, "arxiv_abs_v2", f"https://arxiv.org/abs/{arxiv_id}v2"),
                        (eid, "arxiv_pdf_bare", f"https://arxiv.org/pdf/{arxiv_id}"),
                        (eid, "arxiv_pdf_ext", f"https://arxiv.org/pdf/{arxiv_id}.pdf"),
                        (eid, "arxiv_pdf_v1", f"https://arxiv.org/pdf/{arxiv_id}v1"),
                        (eid, "arxiv_pdf_v1_ext", f"https://arxiv.org/pdf/{arxiv_id}v1.pdf"),
                    ]
                )
    return cases


_EVAL_ONLY_VARIANT_CASES = _build_eval_only_url_variants()


def test_issue_33_variant_suite_covers_all_eval_only_entries_and_exceeds_43_cases() -> None:
    catalog = load_catalog()
    expected_eval_ids = {
        e["id"] for e in catalog["entries"] if e["allowed_purposes"] == ["eval_only"]
    }
    covered_ids = {eid for eid, _, _ in _EVAL_ONLY_VARIANT_CASES}
    assert covered_ids == expected_eval_ids
    assert len(_EVAL_ONLY_VARIANT_CASES) >= 43








def _build_25_catalog_mutations() -> list[tuple[str, Callable[[dict[str, Any]], None], bool, bool]]:
    """Return 25 single-field catalog mutations and expected (py_rejects, schema_rejects) outcomes."""

    def _m01_root_extra(c: dict[str, Any]) -> None:
        c["unexpected_root"] = True

    def _m02_entry_extra(c: dict[str, Any]) -> None:
        c["entries"][0]["unexpected_entry_key"] = 123

    def _m03_bad_schema_version(c: dict[str, Any]) -> None:
        c["schema_version"] = "2.0.0"

    def _m04_bad_id_slug(c: dict[str, Any]) -> None:
        c["entries"][0]["id"] = "Invalid Uppercase ID"

    def _m05_http_link(c: dict[str, Any]) -> None:
        c["entries"][0]["links"][0]["url"] = "http://github.com/yaniguan/auto-lab"

    def _m06_bad_modality(c: dict[str, Any]) -> None:
        c["entries"][0]["analytical_modalities"] = ["Neutron_Reflectometry"]

    def _m07_eval_only_null_warning(c: dict[str, Any]) -> None:
        e = next(x for x in c["entries"] if x["id"] == "lab-bench")
        e["contamination_warning"] = None

    def _m08_empty_huggingface_id(c: dict[str, Any]) -> None:
        c["entries"][0]["huggingface_id"] = ""

    def _m09_whitespace_doi(c: dict[str, Any]) -> None:
        c["entries"][0]["doi"] = "   "

    def _m10_duplicate_purpose_item(c: dict[str, Any]) -> None:
        c["entries"][0]["allowed_purposes"] = ["tool_integration", "tool_integration"]

    def _m11_impossible_month_day(c: dict[str, Any]) -> None:
        c["entries"][0]["last_checked"] = "2026-13-45"

    def _m12_non_leap_feb_29(c: dict[str, Any]) -> None:
        c["entries"][0]["last_checked"] = "2026-02-29"

    def _m13_unknown_spdx_id(c: dict[str, Any]) -> None:
        c["entries"][0]["spdx_license"] = "UnknownMadeUp-9.9"

    def _m14_lowercase_or_operator(c: dict[str, Any]) -> None:
        c["entries"][0]["spdx_license"] = "MIT or Apache-2.0"

    def _m15_unbalanced_spdx_parens(c: dict[str, Any]) -> None:
        c["entries"][0]["spdx_license"] = "(MIT OR Apache-2.0"

    def _m16_loopback_link(c: dict[str, Any]) -> None:
        c["entries"][0]["links"][0]["url"] = "https://127.0.0.1/internal"

    def _m17_localhost_link(c: dict[str, Any]) -> None:
        c["entries"][0]["links"][0]["url"] = "https://localhost/internal"

    def _m18_private_ip_evidence(c: dict[str, Any]) -> None:
        c["entries"][0]["license_evidence"] = "https://10.0.0.8/LICENSE"

    def _m19_duplicate_entry_id(c: dict[str, Any]) -> None:
        c["entries"][1]["id"] = c["entries"][0]["id"]

    def _m20_duplicate_platform_id(c: dict[str, Any]) -> None:
        ot = next(x for x in c["entries"] if x["id"] == "opentrons")
        ot["hardware_capabilities"]["profiles"][1]["platform_id"] = "opentrons_ot2"

    def _m21_inverted_volume_bounds(c: dict[str, Any]) -> None:
        ot = next(x for x in c["entries"] if x["id"] == "opentrons")
        ot["hardware_capabilities"]["min_volume_ul"] = 2000.0
        ot["hardware_capabilities"]["max_volume_ul"] = 10.0

    def _m22_inverted_temp_bounds(c: dict[str, Any]) -> None:
        ot = next(x for x in c["entries"] if x["id"] == "opentrons")
        ot["hardware_capabilities"]["min_temp_c"] = 120.0
        ot["hardware_capabilities"]["max_temp_c"] = 20.0

    def _m23_undeclared_category(c: dict[str, Any]) -> None:
        c["categories"] = [cat for cat in c["categories"] if cat["id"] != "dataset"]

    def _m24_share_alike_train_commercial(c: dict[str, Any]) -> None:
        ord_e = next(x for x in c["entries"] if x["id"] == "open-reaction-database")
        ord_e["allowed_purposes"] = ["train_commercial", "train_academic"]

    def _m25_generic_deed_dataset_evidence(c: dict[str, Any]) -> None:
        wlp = next(x for x in c["entries"] if x["id"] == "wlp")
        wlp["license_evidence"] = "https://creativecommons.org/licenses/by/4.0/"

    return [
        ("01_root_extra_property", _m01_root_extra, True, True),
        ("02_entry_extra_property", _m02_entry_extra, True, True),
        ("03_bad_schema_version", _m03_bad_schema_version, True, True),
        ("04_bad_entry_id_slug", _m04_bad_id_slug, True, True),
        ("05_http_scheme_link", _m05_http_link, True, True),
        ("06_bad_modality_enum", _m06_bad_modality, True, True),
        ("07_eval_only_null_warning", _m07_eval_only_null_warning, True, True),
        ("08_empty_huggingface_id", _m08_empty_huggingface_id, True, True),
        ("09_whitespace_only_doi", _m09_whitespace_doi, True, True),
        ("10_duplicate_purpose_item", _m10_duplicate_purpose_item, True, True),
        ("11_impossible_month_day_date", _m11_impossible_month_day, True, True),
        ("12_non_leap_feb_29_date", _m12_non_leap_feb_29, True, False),
        ("13_unknown_spdx_id", _m13_unknown_spdx_id, True, False),
        ("14_lowercase_or_operator", _m14_lowercase_or_operator, True, False),
        ("15_unbalanced_spdx_parens", _m15_unbalanced_spdx_parens, True, False),
        ("16_loopback_ip_link", _m16_loopback_link, True, False),
        ("17_localhost_link", _m17_localhost_link, True, False),
        ("18_private_ip_license_evidence", _m18_private_ip_evidence, True, False),
        ("19_duplicate_entry_id", _m19_duplicate_entry_id, True, False),
        ("20_duplicate_platform_id", _m20_duplicate_platform_id, True, False),
        ("21_inverted_volume_bounds", _m21_inverted_volume_bounds, True, False),
        ("22_inverted_temp_bounds", _m22_inverted_temp_bounds, True, False),
        ("23_undeclared_root_category", _m23_undeclared_category, True, False),
        ("24_share_alike_train_commercial", _m24_share_alike_train_commercial, True, False),
        ("25_generic_deed_dataset_evidence", _m25_generic_deed_dataset_evidence, True, False),
    ]


@pytest.mark.parametrize(
    ("name", "mutator", "expected_py_rejects", "expected_schema_rejects"),
    _build_25_catalog_mutations(),
    ids=[item[0] for item in _build_25_catalog_mutations()],
)
def test_issue_34_differential_25_mutations_python_vs_json_schema(
    name: str,
    mutator: Callable[[dict[str, Any]], None],
    expected_py_rejects: bool,
    expected_schema_rejects: bool,
) -> None:
    """Issue #34: Differential validation matrix across 25 single-field catalog mutations."""
    _ = name
    base_catalog = load_catalog(validate=False)
    schema = load_schema()
    assert "Python-only" in schema["description"]

    mutated = copy.deepcopy(base_catalog)
    mutator(mutated)

    py_rejects = bool(validate_catalog(mutated))
    schema_rejects = bool(list(jsonschema.Draft202012Validator(schema).iter_errors(mutated)))

    assert py_rejects is expected_py_rejects
    assert schema_rejects is expected_schema_rejects




