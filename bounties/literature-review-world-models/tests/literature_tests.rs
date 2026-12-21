use literature_review_world_models::{
    benchmark_protocol, baseline_recommendations, count_by_topic, literature_matrix,
    reproduced_entries, verify_identifiers, Topic,
};

#[test]
fn test_literature_matrix_not_empty() {
    let matrix = literature_matrix();
    assert!(!matrix.is_empty(), "Literature matrix must contain entries");
    println!("Total literature entries: {}", matrix.len());
}

#[test]
fn test_all_topics_covered() {
    let counts = count_by_topic();
    let topics = [
        Topic::ActiveInference,
        Topic::LatentWorldModel,
        Topic::JEPA,
        Topic::ObjectCentric,
        Topic::ContinualLearning,
        Topic::TestTimeAdaptation,
    ];

    for topic in &topics {
        let count = counts.get(topic).unwrap_or(&0);
        assert!(
            *count > 0,
            "Topic {:?} has no entries (need at least 1)",
            topic
        );
        println!("Topic {:?}: {} entries", topic, count);
    }
}

#[test]
fn test_identifiers_are_valid() {
    if let Err(e) = verify_identifiers() {
        panic!("Identifier verification failed: {}", e);
    }
    println!("All identifiers verified successfully");
}

#[test]
fn test_reproduced_entries_exist() {
    let reproduced = reproduced_entries();
    assert!(
        !reproduced.is_empty(),
        "Must have at least one reproduced entry"
    );
    println!("Reproduced entries: {}", reproduced.len());
    for entry in &reproduced {
        println!("  - {} ({})", entry.title, entry.identifier);
    }
}

#[test]
fn test_baseline_recommendations_not_empty() {
    let recs = baseline_recommendations();
    assert!(!recs.is_empty(), "Must have baseline recommendations");
    println!("Baseline recommendations: {}", recs.len());
    for (i, rec) in recs.iter().enumerate() {
        println!("{}. {}", i + 1, rec);
    }
}

#[test]
fn test_benchmark_protocol_not_empty() {
    let protocol = benchmark_protocol();
    assert!(!protocol.is_empty(), "Benchmark protocol must not be empty");
    assert!(
        protocol.contains("Reproducibility Requirements"),
        "Protocol must include reproducibility section"
    );
    println!("Benchmark protocol length: {} chars", protocol.len());
}

#[test]
fn test_all_entries_have_required_fields() {
    let matrix = literature_matrix();
    for entry in &matrix {
        assert!(!entry.title.is_empty(), "Entry must have title");
        assert!(!entry.authors.is_empty(), "Entry must have authors");
        assert!(entry.year > 0, "Entry must have valid year");
        assert!(!entry.identifier.is_empty(), "Entry must have identifier");
        assert!(!entry.contribution.is_empty(), "Entry must have contribution");
        assert!(!entry.notes.is_empty(), "Entry must have notes");
    }
    println!("All entries have required fields");
}

#[test]
fn test_code_urls_are_valid_format() {
    let matrix = literature_matrix();
    for entry in &matrix {
        if let Some(url) = entry.code_url {
            assert!(
                url.starts_with("https://") || url.starts_with("http://"),
                "Code URL for '{}' must be http(s): {}",
                entry.title,
                url
            );
        }
    }
    println!("All code URLs have valid format");
}

#[test]
fn test_topic_as_str() {
    assert_eq!(Topic::ActiveInference.as_str(), "active-inference");
    assert_eq!(Topic::LatentWorldModel.as_str(), "latent-world-model");
    assert_eq!(Topic::JEPA.as_str(), "jepa");
    assert_eq!(Topic::ObjectCentric.as_str(), "object-centric");
    assert_eq!(Topic::ContinualLearning.as_str(), "continual-learning");
    assert_eq!(
        Topic::TestTimeAdaptation.as_str(),
        "test-time-adaptation"
    );
}
