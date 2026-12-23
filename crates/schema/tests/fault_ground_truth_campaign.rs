//! Contract tests for the closed v0 aggregate ground-truth campaign schema.

use inferspec_schema::{
    AttentionSelfOnlyMaskFault, BlobDigest, EarliestObservable, FixtureId, GenerationIdentity,
    GeneratorKind, GroundTruthCampaignEntry, GroundTruthCampaignSpec, GroundTruthSpec,
    InstanceClassification, KvKeyPositionAdvanceFault, MlpOutputContributionOmissionFault,
    RopePositionFault, WeightTranspositionFault, canonical_json,
};
use serde_json::{Value, json};

const GENERATION_DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const FIXTURE_A: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const FIXTURE_B: &str = "2222222222222222222222222222222222222222222222222222222222222222";

fn generation() -> GenerationIdentity {
    GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: GENERATION_DIGEST.parse().unwrap(),
    }
}

fn fixture(value: &str) -> FixtureId {
    value.parse().unwrap()
}

fn artifacts(seed: u64, fixture_id: FixtureId, choices: &[u64]) -> Vec<GroundTruthSpec> {
    artifacts_at(seed, fixture_id, choices, 1)
}

fn artifacts_at(
    seed: u64,
    fixture_id: FixtureId,
    choices: &[u64],
    position: u32,
) -> Vec<GroundTruthSpec> {
    vec![
        GroundTruthSpec::new(
            generation(),
            seed,
            choices,
            fixture_id,
            RopePositionFault::new(0, position, 1),
            InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(
                0, position,
            )),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation(),
            seed,
            choices,
            fixture_id,
            WeightTranspositionFault::new(0, position),
            InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(
                0, position,
            )),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation(),
            seed,
            choices,
            fixture_id,
            KvKeyPositionAdvanceFault::new(0, position, 1),
            InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(
                0, position,
            )),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation(),
            seed,
            choices,
            fixture_id,
            MlpOutputContributionOmissionFault::new(0, position),
            InstanceClassification::eligible(EarliestObservable::block_resid_out(0, position)),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation(),
            seed,
            choices,
            fixture_id,
            AttentionSelfOnlyMaskFault::new(0, position),
            InstanceClassification::eligible(EarliestObservable::attention_probabilities(
                0, position,
            )),
        )
        .unwrap(),
    ]
}

fn equivalent_artifacts(seed: u64, fixture_id: FixtureId) -> Vec<GroundTruthSpec> {
    let mut values = artifacts_at(seed, fixture_id, &[1, 2, 3], 0);
    values[4] = GroundTruthSpec::new(
        generation(),
        seed,
        &[1, 2, 3],
        fixture_id,
        AttentionSelfOnlyMaskFault::new(0, 0),
        InstanceClassification::equivalent("the selected query has no prior keys").unwrap(),
    )
    .unwrap();
    values
}

fn campaign() -> GroundTruthCampaignSpec {
    let first = GroundTruthCampaignEntry::from_artifacts(
        0,
        42,
        fixture(FIXTURE_A),
        2,
        &artifacts(42, fixture(FIXTURE_A), &[1, 2, 3]),
    )
    .unwrap();
    let second = GroundTruthCampaignEntry::from_artifacts(
        1,
        43,
        fixture(FIXTURE_B),
        2,
        &artifacts(43, fixture(FIXTURE_B), &[4, 5, 6]),
    )
    .unwrap();
    GroundTruthCampaignSpec::new(generation(), 42, vec![first, second]).unwrap()
}

fn canonical_value(campaign: &GroundTruthCampaignSpec) -> Value {
    serde_json::from_slice(&campaign.canonical_json().unwrap()).unwrap()
}

fn canonical(value: &Value) -> Vec<u8> {
    canonical_json::to_vec(value).unwrap()
}

fn rebind_campaign_identity(value: &mut Value) {
    let object = value.as_object_mut().unwrap();
    object.remove("campaign_identity");
    let identity_input = canonical(value);
    let mut input = b"inferspec.fault-ground-truth-campaign.v0\0".to_vec();
    input.extend_from_slice(&identity_input);
    value.as_object_mut().unwrap().insert(
        "campaign_identity".to_owned(),
        json!(BlobDigest::digest(&input).to_string()),
    );
}

#[test]
fn canonical_roundtrip_and_identity_inputs_are_exact() {
    let campaign = campaign();
    assert_eq!(
        GroundTruthCampaignSpec::schema(),
        "inferspec.fault-ground-truth-campaign"
    );
    assert_eq!(GroundTruthCampaignSpec::version(), 0);
    assert_eq!(
        campaign.target_policy(),
        "layer=0;position=min(1,evaluated_positions-1);offset=+1"
    );
    assert_eq!(campaign.base_seed(), 42);
    assert_eq!(campaign.count(), 2);
    assert_eq!(campaign.entries().len(), 2);
    assert_eq!(campaign.entries()[0].evaluated_positions(), 2);
    assert_eq!(campaign.entries()[1].evaluated_positions(), 2);
    assert_eq!(
        campaign.entries()[0].choice_sequence_digest(),
        artifacts(42, fixture(FIXTURE_A), &[1, 2, 3])[0].choice_sequence_digest()
    );

    let bytes = campaign.canonical_json().unwrap();
    let parsed = GroundTruthCampaignSpec::from_canonical_json(&bytes).unwrap();
    assert_eq!(parsed, campaign);
    assert_eq!(parsed.canonical_json().unwrap(), bytes);
    assert_eq!(parsed.entries()[0].evaluated_positions(), 2);

    let value = canonical_value(&campaign);
    let mut without_campaign_identity = value.clone();
    let campaign_identity = without_campaign_identity
        .as_object_mut()
        .unwrap()
        .remove("campaign_identity")
        .unwrap();
    let identity_input = canonical(&without_campaign_identity);
    let mut campaign_identity_input = b"inferspec.fault-ground-truth-campaign.v0\0".to_vec();
    campaign_identity_input.extend_from_slice(&identity_input);
    assert_eq!(
        campaign_identity,
        json!(BlobDigest::digest(&campaign_identity_input).to_string())
    );

    let entries = value["entries"].as_array().unwrap();
    let mut corpus_input = b"inferspec.fault-ground-truth-corpus.v0\0".to_vec();
    corpus_input.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for entry in entries {
        corpus_input.extend_from_slice(
            entry["ordinal"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
                .to_le_bytes()
                .as_slice(),
        );
        corpus_input.extend_from_slice(
            entry["seed"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
                .to_le_bytes()
                .as_slice(),
        );
        let fixture_id: FixtureId = entry["fixture_id"].as_str().unwrap().parse().unwrap();
        corpus_input.extend_from_slice(fixture_id.as_bytes());
    }
    assert_eq!(
        value["corpus_identity"],
        json!(BlobDigest::digest(&corpus_input).to_string())
    );
}

#[test]
fn campaign_identity_changes_for_artifact_or_fixture_changes() {
    let original = campaign();
    let changed_artifacts = GroundTruthCampaignEntry::from_artifacts(
        0,
        42,
        fixture(FIXTURE_A),
        2,
        &artifacts(42, fixture(FIXTURE_A), &[9, 2, 3]),
    )
    .unwrap();
    let changed_artifact_campaign = GroundTruthCampaignSpec::new(
        generation(),
        42,
        vec![
            changed_artifacts,
            GroundTruthCampaignEntry::from_artifacts(
                1,
                43,
                fixture(FIXTURE_B),
                2,
                &artifacts(43, fixture(FIXTURE_B), &[4, 5, 6]),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        original.corpus_identity(),
        changed_artifact_campaign.corpus_identity()
    );
    assert_ne!(
        original.campaign_identity(),
        changed_artifact_campaign.campaign_identity()
    );

    let evaluated_position_campaign = GroundTruthCampaignSpec::new(
        generation(),
        42,
        vec![
            GroundTruthCampaignEntry::from_artifacts(
                0,
                42,
                fixture(FIXTURE_A),
                3,
                &artifacts(42, fixture(FIXTURE_A), &[1, 2, 3]),
            )
            .unwrap(),
            GroundTruthCampaignEntry::from_artifacts(
                1,
                43,
                fixture(FIXTURE_B),
                3,
                &artifacts(43, fixture(FIXTURE_B), &[4, 5, 6]),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        original.corpus_identity(),
        evaluated_position_campaign.corpus_identity()
    );
    assert_ne!(
        original.campaign_identity(),
        evaluated_position_campaign.campaign_identity()
    );

    let changed_fixture = GroundTruthCampaignEntry::from_artifacts(
        0,
        42,
        fixture(FIXTURE_B),
        2,
        &artifacts(42, fixture(FIXTURE_B), &[1, 2, 3]),
    )
    .unwrap();
    let changed_fixture_campaign = GroundTruthCampaignSpec::new(
        generation(),
        42,
        vec![
            changed_fixture,
            GroundTruthCampaignEntry::from_artifacts(
                1,
                43,
                fixture(FIXTURE_A),
                2,
                &artifacts(43, fixture(FIXTURE_A), &[4, 5, 6]),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    assert_ne!(
        original.corpus_identity(),
        changed_fixture_campaign.corpus_identity()
    );
    assert_ne!(
        original.campaign_identity(),
        changed_fixture_campaign.campaign_identity()
    );
}

#[test]
fn entry_rejects_wrong_seed_fixture_generation_choices_and_fault_order() {
    let fixture_id = fixture(FIXTURE_A);
    let specs = artifacts(42, fixture_id, &[1, 2, 3]);

    let mut wrong_seed = specs.clone();
    wrong_seed[0] = GroundTruthSpec::new(
        generation(),
        43,
        &[1, 2, 3],
        fixture_id,
        RopePositionFault::new(0, 1, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
    )
    .unwrap();
    assert!(GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_seed).is_err());

    let mut wrong_fixture = specs.clone();
    wrong_fixture[0] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture(FIXTURE_B),
        RopePositionFault::new(0, 1, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_fixture).is_err()
    );

    let mut wrong_order = specs.clone();
    wrong_order.swap(0, 1);
    assert!(GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_order).is_err());

    let different_generation = GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: FIXTURE_B.parse().unwrap(),
    };
    let mut wrong_generation = specs;
    wrong_generation[0] = GroundTruthSpec::new(
        different_generation,
        42,
        &[1, 2, 3],
        fixture_id,
        RopePositionFault::new(0, 1, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_generation).is_err()
    );

    let mut inconsistent_choices = artifacts(42, fixture_id, &[1, 2, 3]);
    inconsistent_choices[4] = GroundTruthSpec::new(
        generation(),
        42,
        &[],
        fixture_id,
        AttentionSelfOnlyMaskFault::new(0, 1),
        InstanceClassification::eligible(EarliestObservable::attention_probabilities(0, 1)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &inconsistent_choices)
            .is_err()
    );
}

#[test]
fn entry_enforces_fixed_target_policy_and_positive_evaluated_positions() {
    let fixture_id = fixture(FIXTURE_A);
    let valid = artifacts(42, fixture_id, &[1, 2, 3]);

    let mut wrong_layer = valid.clone();
    wrong_layer[0] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id,
        RopePositionFault::new(1, 1, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(1, 1)),
    )
    .unwrap();
    assert!(GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_layer).is_err());

    let mut wrong_position = valid.clone();
    wrong_position[2] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id,
        KvKeyPositionAdvanceFault::new(0, 0, 1),
        InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(0, 0)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_position).is_err()
    );

    let mut wrong_rope_offset = valid.clone();
    wrong_rope_offset[0] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id,
        RopePositionFault::new(0, 1, 2),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_rope_offset).is_err()
    );

    let mut wrong_kv_offset = valid.clone();
    wrong_kv_offset[2] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id,
        KvKeyPositionAdvanceFault::new(0, 1, -1),
        InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(0, 1)),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 2, &wrong_kv_offset).is_err()
    );

    assert!(GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 0, &valid).is_err());

    let mut malformed = canonical_value(&campaign());
    malformed["entries"][0]["evaluated_positions"] = json!(0);
    assert!(GroundTruthCampaignSpec::from_canonical_json(&canonical(&malformed)).is_err());
}

#[test]
fn campaign_rejects_bad_ordinals_seeds_overflow_and_duplicate_fixtures() {
    let first = GroundTruthCampaignEntry::from_artifacts(
        1,
        43,
        fixture(FIXTURE_A),
        2,
        &artifacts(43, fixture(FIXTURE_A), &[1]),
    )
    .unwrap();
    assert!(GroundTruthCampaignSpec::new(generation(), 42, vec![first]).is_err());

    let first = GroundTruthCampaignEntry::from_artifacts(
        0,
        42,
        fixture(FIXTURE_A),
        2,
        &artifacts(42, fixture(FIXTURE_A), &[1]),
    )
    .unwrap();
    let second = GroundTruthCampaignEntry::from_artifacts(
        1,
        43,
        fixture(FIXTURE_A),
        2,
        &artifacts(43, fixture(FIXTURE_A), &[2]),
    )
    .unwrap();
    assert!(GroundTruthCampaignSpec::new(generation(), 42, vec![first, second]).is_err());

    let overflowing = GroundTruthCampaignEntry::from_artifacts(
        0,
        u64::MAX,
        fixture(FIXTURE_A),
        2,
        &artifacts(u64::MAX, fixture(FIXTURE_A), &[1]),
    )
    .unwrap();
    let overflowing_second = GroundTruthCampaignEntry::from_artifacts(
        1,
        0,
        fixture(FIXTURE_B),
        2,
        &artifacts(0, fixture(FIXTURE_B), &[2]),
    )
    .unwrap();
    assert!(
        GroundTruthCampaignSpec::new(
            generation(),
            u64::MAX,
            vec![overflowing, overflowing_second]
        )
        .is_err()
    );
}

#[test]
fn parser_rejects_identity_tampering_unknown_policy_and_noncanonical_bytes() {
    let campaign = campaign();
    let mut tampered = canonical_value(&campaign);
    tampered["campaign_identity"] = json!(BlobDigest::digest(b"tampered").to_string());
    assert!(GroundTruthCampaignSpec::from_canonical_json(&canonical(&tampered)).is_err());

    let mut unknown = canonical_value(&campaign);
    unknown["policy"] = json!("verdict");
    assert!(GroundTruthCampaignSpec::from_canonical_json(&canonical(&unknown)).is_err());

    let bytes = campaign.canonical_json().unwrap();
    let mut noncanonical = b" ".to_vec();
    noncanonical.extend_from_slice(&bytes);
    assert!(GroundTruthCampaignSpec::from_canonical_json(&noncanonical).is_err());

    let mut wrong_count = canonical_value(&campaign);
    wrong_count["count"] = json!("1");
    assert!(GroundTruthCampaignSpec::from_canonical_json(&canonical(&wrong_count)).is_err());
}

#[test]
fn classification_summary_retains_first_difference_and_equivalent_reason() {
    let fixture_id = fixture(FIXTURE_A);
    let artifacts = equivalent_artifacts(42, fixture_id);
    let entry = GroundTruthCampaignEntry::from_artifacts(0, 42, fixture_id, 1, &artifacts).unwrap();
    let mask = &entry.artifacts()[4];
    assert_eq!(mask.classification().kind(), "equivalent");
    assert_eq!(
        mask.classification().reason(),
        Some("the selected query has no prior keys")
    );
    assert_eq!(mask.classification().first_difference(), None);
    assert_eq!(
        entry.artifacts()[0].classification().first_difference(),
        Some(EarliestObservable::attention_query_post_rope(0, 0))
    );

    let campaign = GroundTruthCampaignSpec::new(generation(), 42, vec![entry]).unwrap();
    let parsed =
        GroundTruthCampaignSpec::from_canonical_json(&campaign.canonical_json().unwrap()).unwrap();
    assert_eq!(
        parsed.entries()[0].artifacts()[4].classification().reason(),
        Some("the selected query has no prior keys")
    );
}

#[test]
fn detached_artifact_verification_checks_shape_and_digest() {
    let campaign = campaign();
    let fixture_a = fixture(FIXTURE_A);
    let fixture_b = fixture(FIXTURE_B);
    let detached = vec![
        artifacts(42, fixture_a, &[1, 2, 3]),
        artifacts(43, fixture_b, &[4, 5, 6]),
    ];
    campaign.verify_artifacts(&detached).unwrap();
    campaign.entries()[0]
        .verify_artifacts(&detached[0])
        .unwrap();

    let error = campaign.verify_artifacts(&detached[..1]).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactEntryCount {
            expected: 2,
            actual: 1
        }
    ));

    let mut missing = detached.clone();
    missing[0].pop();
    let error = campaign.verify_artifacts(&missing).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactCount {
            entry: 0,
            expected: 5,
            actual: 4
        }
    ));

    let mut extra = detached.clone();
    let duplicate = extra[0][0].clone();
    extra[0].push(duplicate);
    let error = campaign.verify_artifacts(&extra).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactCount {
            entry: 0,
            expected: 5,
            actual: 6
        }
    ));

    let mut wrong_choices = detached.clone();
    wrong_choices[0] = artifacts(42, fixture_a, &[9, 2, 3]);
    let error = campaign.verify_artifacts(&wrong_choices).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "choice sequence digest"
        }
    ));

    let mut wrong_digest_manifest = canonical_value(&campaign);
    wrong_digest_manifest["entries"][0]["artifacts"][0]["artifact_digest"] =
        json!(BlobDigest::digest(b"wrong artifact digest").to_string());
    rebind_campaign_identity(&mut wrong_digest_manifest);
    let wrong_digest_manifest =
        GroundTruthCampaignSpec::from_canonical_json(&canonical(&wrong_digest_manifest)).unwrap();
    let error = wrong_digest_manifest
        .verify_artifacts(&detached)
        .unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "canonical artifact digest"
        }
    ));
}

#[test]
fn detached_artifact_verification_checks_metadata_mismatches() {
    let campaign = campaign();
    let fixture_a = fixture(FIXTURE_A);
    let fixture_b = fixture(FIXTURE_B);
    let detached = vec![
        artifacts(42, fixture_a, &[1, 2, 3]),
        artifacts(43, fixture_b, &[4, 5, 6]),
    ];

    let mut wrong_classification = detached.clone();
    wrong_classification[0][0] = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_a,
        RopePositionFault::new(0, 1, 1),
        InstanceClassification::equivalent("detached classification changed").unwrap(),
    )
    .unwrap();
    let error = campaign
        .verify_artifacts(&wrong_classification)
        .unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "classification"
        }
    ));

    let mut wrong_fault = detached.clone();
    wrong_fault[0].swap(0, 1);
    let error = campaign.verify_artifacts(&wrong_fault).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "fault kind or order"
        }
    ));

    let wrong_seed = vec![artifacts(43, fixture_a, &[1, 2, 3]), detached[1].clone()];
    let error = campaign.verify_artifacts(&wrong_seed).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "seed"
        }
    ));

    let wrong_fixture = vec![artifacts(42, fixture_b, &[1, 2, 3]), detached[1].clone()];
    let error = campaign.verify_artifacts(&wrong_fixture).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "fixture identity"
        }
    ));

    let different_generation = GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: FIXTURE_B.parse().unwrap(),
    };
    let mut wrong_generation = detached.clone();
    wrong_generation[0][0] = GroundTruthSpec::new(
        different_generation,
        42,
        &[1, 2, 3],
        fixture_a,
        RopePositionFault::new(0, 1, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
    )
    .unwrap();
    let error = campaign.verify_artifacts(&wrong_generation).unwrap_err();
    assert!(matches!(
        error,
        inferspec_schema::GroundTruthCampaignError::ArtifactMismatch {
            entry: 0,
            artifact: 0,
            reason: "generation identity"
        }
    ));
}
