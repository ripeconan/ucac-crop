#!/usr/bin/env python3
"""Freeze the NRW B0 ROOT -> official LWK heading -> crop-code tree.

The previous JSON parser followed PDF text order but missed two-column section
headers, incorrectly assigning many codes to Getreide.  The mappings below are a
literal transcription of the bold section boundaries visually checked on pages
3--8 of the official LWK 2022 codebook.  Code 54 occurs once in the NRW sequence
data but is absent from that codebook and is therefore forced to LEGACY_OTHER.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


GROUP_CODES = {
    "Spezielle_Greening_Fruchtarten": {50, 51, 56, 57},
    "Getreide": set(range(112, 189)),
    "Eiweisspflanzen": set(range(210, 293)),
    "Oelsaaten": set(range(311, 394)),
    "Ackerfutter": set(range(411, 434)),
    "Dauergruenland": {459, 480, 492},
    "Zierpflanzen": set(range(510, 521)) | set(range(721, 800)),
    "Stilllegung_Aufforstung": {563, 564, 567, 572, 573, 574, 575, 576, 583, 590, 599},
    "Aus_der_Produktion_genommen": {591, 592, 593, 594, 595},
    "Hackfruechte": {602, 603, 604},
    "Gemuese": set(range(612, 650)),
    "Kuechenkraeuter_Heil_Gewuerzpflanzen": set(range(651, 687)),
    "Andere_Handelsgewaechse": set(range(701, 711)),
    "Energiepflanzen": set(range(802, 807)),
    "Dauerkulturen": set(range(822, 867)),
    "Sonstige_Flaechen": {907, 910, 911, 912, 914, 924, 956, 972, 973,
                           983, 994, 995, 996, 999},
}

MANUAL_OFFICIAL_ROWS = {
    50: "Mischkulturen Saatgutmischung",
    51: "Mischkulturen in Reihenanbau",
    56: "OeVF-Streifen AL (inkl. Puffer, Wald- und Feldrand)",
    57: "OeVF-Streifen DGL",
    956: "Aufforstung nach der Einkommensverlustpraemie ab 2015",
    996: "Voruebergehende unbefestigte Mieten auf AL",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def official_group(code: int) -> str | None:
    matches = [name for name, codes in GROUP_CODES.items() if code in codes]
    if len(matches) > 1:
        raise AssertionError(f"Official group overlap for code {code}: {matches}")
    return matches[0] if matches else None


def build_tree(parsed_json: Path, subset_csv: Path, codebook_pdf: Path) -> dict:
    parsed = json.loads(parsed_json.read_text(encoding="utf-8"))
    names = {int(row["code"]): str(row["name"]) for row in parsed}
    names.update(MANUAL_OFFICIAL_ROWS)
    subset = pd.read_csv(subset_csv)
    label_columns = [f"CODE_{year}" for year in range(2019, 2023)]
    observed = sorted({int(value) for column in label_columns
                       for value in subset[column].dropna().tolist()})
    leaves = []
    for code in observed:
        group = official_group(code)
        source = "official_lwk_2022" if group is not None and code in names else "legacy_unmapped"
        if source == "legacy_unmapped":
            group = "LEGACY_OTHER"
        leaves.append({
            "code": code,
            "group": group,
            "name": names.get(code, f"Legacy/unmapped code {code}"),
            "source": source,
        })
    missing_official = [row["code"] for row in leaves if row["source"] != "official_lwk_2022"]
    if missing_official != [54]:
        raise AssertionError(f"Unexpected codes absent from official 2022 codebook: {missing_official}")
    return {
        "schema_version": 1,
        "tree": "ROOT -> official LWK 2022 bold section heading -> crop code",
        "group_rule": "literal page-3--8 section-boundary transcription; not leading digit",
        "long_tail_rule": {
            "support_scope": "backbone-train field-years only",
            "minimum_support": 20,
            "merge": "group-specific OTHER; legacy/unmapped always ROOT/LEGACY_OTHER",
        },
        "source_pdf": codebook_pdf.name,
        "source_pdf_sha256": sha256_file(codebook_pdf),
        "parsed_json": parsed_json.name,
        "parsed_json_sha256": sha256_file(parsed_json),
        "subset": subset_csv.name,
        "subset_sha256": sha256_file(subset_csv),
        "observed_code_count": len(observed),
        "official_mapped_count": len(observed) - len(missing_official),
        "legacy_unmapped_codes": missing_official,
        "leaves": leaves,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed-json", default="data_sources/nrw_field/codebook/lwk_2022_codes.json")
    parser.add_argument("--subset", default="data_sources/nrw_b0_subset_v2.csv")
    parser.add_argument("--pdf", default="data_sources/nrw_field/codebook/lwk_2022_fruchtarten.pdf")
    parser.add_argument("--output", default="data_sources/nrw_field/codebook/nrw_b0_official_tree.json")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tree = build_tree(Path(args.parsed_json), Path(args.subset), Path(args.pdf))
    output.write_text(json.dumps(tree, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(output), "observed": tree["observed_code_count"],
                      "official": tree["official_mapped_count"],
                      "legacy": tree["legacy_unmapped_codes"]}, indent=2))


if __name__ == "__main__":
    main()
