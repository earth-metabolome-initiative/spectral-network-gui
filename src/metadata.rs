use std::collections::HashMap;
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

use spectral_matcher::taxonomy::short_inchikey;

const TAXONOMY_COLUMN_NAMES: [&str; 10] = [
    "organism_taxonomy_01domain",
    "organism_taxonomy_02kingdom",
    "organism_taxonomy_03phylum",
    "organism_taxonomy_04class",
    "organism_taxonomy_05order",
    "organism_taxonomy_06family",
    "organism_taxonomy_07tribe",
    "organism_taxonomy_08genus",
    "organism_taxonomy_09species",
    "organism_taxonomy_10varietas",
];

/// One LOTUS row, as shown next to a structure that has the row's short InChIKey.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LotusOccurrence {
    pub compound_name: Option<String>,
    pub organism_name: String,
    pub organism_wikidata: Option<String>,
    pub compound_wikidata: Option<String>,
    pub reference_doi: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct LotusOccurrenceIndex {
    by_short_inchikey: HashMap<String, Vec<LotusOccurrence>>,
}

impl LotusOccurrenceIndex {
    pub fn occurrences_for_short_inchikey(
        &self,
        short_inchikey: &str,
    ) -> Option<&[LotusOccurrence]> {
        self.by_short_inchikey
            .get(short_inchikey)
            .map(Vec::as_slice)
    }
}

#[derive(Clone, Debug)]
pub struct LoadedLotusMetadata {
    pub source_label: String,
    pub index: Arc<LotusOccurrenceIndex>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_lotus_path(path: &Path) -> Result<LoadedLotusMetadata, String> {
    let bytes =
        std::fs::read(path).map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    load_lotus_bytes(&path.display().to_string(), &bytes)
}

pub fn load_lotus_bytes(source_label: &str, bytes: &[u8]) -> Result<LoadedLotusMetadata, String> {
    parse_lotus_reader(source_label, bytes)
}

fn parse_lotus_reader<R: Read>(
    source_label: &str,
    reader: R,
) -> Result<LoadedLotusMetadata, String> {
    let mut csv = csv::Reader::from_reader(reader);
    let headers = csv
        .headers()
        .map_err(|err| format!("failed to read LOTUS header: {err}"))?
        .clone();

    let short_inchikey_idx = header_index(&headers, "structure_inchikey")?;
    let organism_name_idx = header_index(&headers, "organism_name")?;
    let organism_wikidata_idx = header_index(&headers, "organism_wikidata")?;
    let compound_name_indices = optional_header_indices_any(
        &headers,
        &[
            "structure_nameTraditional",
            "traditional_name",
            "structure_nameIupac",
            "iupac_name",
            "structure_name",
            "compound_name",
        ],
    );
    let compound_wikidata_idx =
        optional_header_index_any(&headers, &["structure_wikidata", "compound_wikidata"]);
    let reference_doi_idx = optional_header_index_any(&headers, &["reference_doi", "doi"]);
    for name in TAXONOMY_COLUMN_NAMES {
        header_index(&headers, name)?;
    }

    let mut by_short_inchikey: HashMap<String, Vec<LotusOccurrence>> = HashMap::new();

    for record in csv.records() {
        let record = record.map_err(|err| format!("failed to parse LOTUS row: {err}"))?;
        if let Some(position) = record
            .position()
            .filter(|_| record.as_slice().contains(['\n', '\r']))
        {
            return Err(format!(
                "LOTUS row at line {} contains a line break, which an unescaped quotation mark causes",
                position.line()
            ));
        }

        let Some(short_key) = record.get(short_inchikey_idx).and_then(short_inchikey) else {
            continue;
        };
        let organism_name = record
            .get(organism_name_idx)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("")
            .to_string();
        if organism_name.is_empty() {
            continue;
        }

        let organism_wikidata = record
            .get(organism_wikidata_idx)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);
        let compound_name = compound_name_indices.iter().find_map(|idx| {
            record
                .get(*idx)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned)
        });
        let compound_wikidata = compound_wikidata_idx
            .and_then(|idx| record.get(idx))
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .and_then(normalized_qid);
        let reference_doi = reference_doi_idx
            .and_then(|idx| record.get(idx))
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned);

        by_short_inchikey
            .entry(short_key)
            .or_default()
            .push(LotusOccurrence {
                compound_name,
                organism_name,
                organism_wikidata,
                compound_wikidata,
                reference_doi,
            });
    }

    Ok(LoadedLotusMetadata {
        source_label: source_label.to_string(),
        index: Arc::new(LotusOccurrenceIndex { by_short_inchikey }),
    })
}

fn optional_header_index_any(headers: &csv::StringRecord, targets: &[&str]) -> Option<usize> {
    headers.iter().position(|header| {
        let normalized = normalize_key(header);
        targets
            .iter()
            .any(|target| normalized == normalize_key(target))
    })
}

fn optional_header_indices_any(headers: &csv::StringRecord, targets: &[&str]) -> Vec<usize> {
    targets
        .iter()
        .filter_map(|target| {
            headers
                .iter()
                .position(|header| normalize_key(header) == normalize_key(target))
        })
        .collect()
}

fn header_index(headers: &csv::StringRecord, target: &str) -> Result<usize, String> {
    headers
        .iter()
        .position(|header| header.trim() == target)
        .ok_or_else(|| format!("LOTUS file is missing required column '{target}'"))
}

fn normalize_key(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

fn normalized_qid(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = trimmed
        .rsplit('/')
        .next()
        .filter(|segment| !segment.is_empty())
        .unwrap_or(trimmed);
    let upper = candidate.to_ascii_uppercase();
    let suffix = upper.strip_prefix('Q')?;
    if suffix.chars().all(|ch| ch.is_ascii_digit()) {
        Some(format!("Q{suffix}"))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{LoadedLotusMetadata, load_lotus_bytes};

    fn sample_lotus() -> LoadedLotusMetadata {
        let csv = concat!(
            "structure_inchikey,structure_nameTraditional,structure_wikidata,reference_doi,organism_wikidata,organism_name,organism_taxonomy_01domain,organism_taxonomy_02kingdom,organism_taxonomy_03phylum,organism_taxonomy_04class,organism_taxonomy_05order,organism_taxonomy_06family,organism_taxonomy_07tribe,organism_taxonomy_08genus,organism_taxonomy_09species,organism_taxonomy_10varietas\n",
            "\"ABCDEFGHIJKLMN-AAAA\",Withanolide A,http://www.wikidata.org/entity/Q100,10.1000/alpha,http://www.wikidata.org/entity/Q1,\"Withania somnifera\",Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania somnifera,NA\n",
            "\"ABCDEFGHIJKLMN-BBBB\",Withanolide A,http://www.wikidata.org/entity/Q100,10.1000/beta,http://www.wikidata.org/entity/Q2,\"Withania coagulans\",Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania coagulans,NA\n",
            "\"ZZZZZZZZZZZZZZ-CCCC\",Ginsenoside Rg1,http://www.wikidata.org/entity/Q200,10.1000/gamma,http://www.wikidata.org/entity/Q3,\"Panax ginseng\",Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Apiales,Araliaceae,NA,Panax,Panax ginseng,NA\n"
        );
        load_lotus_bytes("lotus.csv", csv.as_bytes()).expect("lotus should parse")
    }

    #[test]
    fn occurrences_keep_compound_qid_and_reference_doi() {
        let loaded = sample_lotus();
        let occurrences = loaded
            .index
            .occurrences_for_short_inchikey("ABCDEFGHIJKLMN")
            .expect("occurrences");
        assert_eq!(occurrences.len(), 2);
        assert_eq!(
            occurrences[0].compound_name.as_deref(),
            Some("Withanolide A")
        );
        assert_eq!(occurrences[0].compound_wikidata.as_deref(), Some("Q100"));
        assert_eq!(
            occurrences[0].reference_doi.as_deref(),
            Some("10.1000/alpha")
        );
    }

    #[test]
    fn lotus_name_falls_back_to_iupac_per_row() {
        let csv = concat!(
            "structure_inchikey,structure_nameTraditional,structure_nameIupac,structure_wikidata,reference_doi,organism_wikidata,organism_name,organism_taxonomy_01domain,organism_taxonomy_02kingdom,organism_taxonomy_03phylum,organism_taxonomy_04class,organism_taxonomy_05order,organism_taxonomy_06family,organism_taxonomy_07tribe,organism_taxonomy_08genus,organism_taxonomy_09species,organism_taxonomy_10varietas\n",
            "\"ABCDEFGHIJKLMN-AAAA\",,Withaferin A,http://www.wikidata.org/entity/Q100,10.1000/alpha,http://www.wikidata.org/entity/Q1,\"Withania somnifera\",Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania somnifera,NA\n"
        );
        let loaded = load_lotus_bytes("lotus.csv", csv.as_bytes()).expect("lotus should parse");
        let occurrences = loaded
            .index
            .occurrences_for_short_inchikey("ABCDEFGHIJKLMN")
            .expect("occurrences");
        assert_eq!(
            occurrences[0].compound_name.as_deref(),
            Some("Withaferin A")
        );
    }

    const LOTUS_HEADER: &str = "structure_inchikey,structure_nameTraditional,organism_wikidata,organism_name,organism_taxonomy_01domain,organism_taxonomy_02kingdom,organism_taxonomy_03phylum,organism_taxonomy_04class,organism_taxonomy_05order,organism_taxonomy_06family,organism_taxonomy_07tribe,organism_taxonomy_08genus,organism_taxonomy_09species,organism_taxonomy_10varietas\n";
    const LOTUS_ROW: &str = "ABCDEFGHIJKLMN-AAAA,Withanolide A,http://www.wikidata.org/entity/Q1,Withania somnifera,Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania somnifera,NA\n";

    #[test]
    fn refuses_row_with_fewer_cells_than_header() {
        let csv = format!(
            "{LOTUS_HEADER}{LOTUS_ROW}ZZZZZZZZZZZZZZ-CCCC,Ginsenoside Rg1,Q3,Panax ginseng\n"
        );
        let err = load_lotus_bytes("lotus.csv", csv.as_bytes()).expect_err("short row");
        assert!(
            err.contains("found record with 4 fields, but the previous record has 14 fields"),
            "{err}"
        );
    }

    #[test]
    fn refuses_row_holding_a_line_break() {
        let csv = format!(
            "{LOTUS_HEADER}ABCDEFGHIJKLMN-AAAA,\"Withanolide A,Q1,Withania somnifera,Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania somnifera,NA\n{LOTUS_ROW}\",Q1,Withania somnifera,Eukaryota,Archaeplastida,Streptophyta,Magnoliopsida,Solanales,Solanaceae,NA,Withania,Withania somnifera,NA\n"
        );
        let err = load_lotus_bytes("lotus.csv", csv.as_bytes()).expect_err("merged rows");
        assert_eq!(
            err,
            "LOTUS row at line 2 contains a line break, which an unescaped quotation mark causes"
        );
    }
}
