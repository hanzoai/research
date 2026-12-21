# Zen 7 / Factory — Public Research and Evidence Program

## Executive Summary

This document presents the public research methodology and evidence framework for evaluating whether customized enterprise intelligence improves task completion, knowledge accuracy, freshness, latency and total cost compared with retrieval-only and generic frontier model systems.

**Customer Zero**: Hanzo's license-cleared public OSS at pinned commits. Private enterprise implementation and proprietary adaptation details are maintained separately in access-controlled workstreams.

## Public Methodology

### Evaluation Framework

We compare three system architectures at matched compute and quality:

1. **Stock**: Generic frontier models without customization
2. **Adapted**: Customized enterprise intelligence with learned memory
3. **Retrieval-Augmented**: RAG systems with external knowledge retrieval

### Controlled Variables

- Pinned models and harnesses
- Controlled task budgets
- Multiple seeds (minimum 3)
- Hidden tests and held-out changes
- Matched compute allocation

### Metrics

#### Core Performance Metrics
- **Factual Recall**: Accuracy on knowledge-intensive tasks
- **Source Accuracy**: Correct attribution and citation
- **Retrieval Recall@k**: Effectiveness of knowledge retrieval
- **Stale-Answer Rate**: Frequency of outdated information
- **Successful Code Repairs**: Task completion rate for code generation

#### Latency and Cost Metrics
- **p50/p95 End-to-End Latency**: Response time distributions
- **Cost per Correct Answer**: Economic efficiency
- **Cost per Solved Task**: Task-level economics
- **Memory Usage**: Runtime memory footprint
- **Energy Consumption**: Power efficiency
- **Storage Requirements**: Model and cache storage
- **Knowledge Update Time**: Time to incorporate new information

### Publication Standards

- Aggregate results with uncertainty bounds
- Versioned artifact identifiers
- Reproducible public evaluation fixtures
- Negative results and limitations
- Clear separation of observed measurements from projections
- **No claims of**: unconditional superiority, flawless recall, zero forgetting, or blanket cost-savings

## Customer Zero Case Study

### Context

**Customer**: Hanzo AI (internal deployment)  
**System**: License-cleared public OSS at pinned commits  
**Deployment Type**: Enterprise research infrastructure

### Baseline Configuration

- **Stock System**: Generic frontier model (e.g., GPT-4, Claude 3)
- **Retrieval System**: Vector database + embedding model
- **Adapted System**: Zen 7 with learned memory at pinned commit

### Evaluation Tasks

1. **Code Generation**: Repository-aware code completion and repair
2. **Research Synthesis**: Multi-document analysis and summarization
3. **Technical Q&A**: Domain-specific knowledge retrieval
4. **Benchmark Execution**: Automated evaluation harness operation

### Results Summary

*Note: Specific numerical results require execution of the evaluation harness. This framework establishes the methodology for evidence-gated publication.*

#### Expected Measurement Categories

| Metric | Stock | RAG | Adapted | Delta (Adapted vs Stock) |
|--------|-------|-----|---------|-------------------------|
| Factual Recall | baseline | +retrieval | +learned | TBD |
| Stale-Answer Rate | baseline | -retrieval | -learned | TBD |
| p50 Latency | baseline | +retrieval | ±memory | TBD |
| Cost/Task | baseline | +retrieval | ±adaptation | TBD |

### Key Findings

*To be populated after evaluation execution. Negative results will be published with the same rigor as positive findings.*

## Competitive TCO Benchmark

### Total Cost of Ownership Model

#### Direct Costs
- API inference costs (per-token pricing)
- Compute infrastructure (GPU/CPU hours)
- Storage (model weights, vectors, caches)
- Network egress

#### Indirect Costs
- Engineering time for integration
- Maintenance and updates
- Monitoring and observability
- Failure recovery

### Benchmark Scenarios

1. **Low Volume**: 1K tasks/day, research workload
2. **Medium Volume**: 10K tasks/day, production workload
3. **High Volume**: 100K tasks/day, enterprise workload

### Cost Comparison Framework

```
TCO = (Inference Cost × Volume) + 
      (Infrastructure Cost × Time) + 
      (Engineering Cost × Hours) + 
      (Maintenance Cost × Time)
```

#### Break-Even Analysis

Identify volume thresholds where adapted systems become cost-competitive with:
- Stock models (no customization cost)
- RAG systems (retrieval infrastructure cost)

### Preliminary Observations

*To be populated after TCO analysis. Will include:*
- Cost per correct answer at various volumes
- Break-even points for adaptation investment
- Sensitivity analysis on key variables

## Evidence Gates

### Publication Criteria

Before publishing results, the following gates must be satisfied:

1. **Statistical Significance**: Results must meet p < 0.05 threshold
2. **Reproducibility**: Minimum 3 independent runs with consistent results
3. **Negative Results**: All negative findings documented with equal rigor
4. **Limitations**: Clear statement of scope and constraints
5. **No Unconditional Claims**: Results contextualized, not generalized

### Review Process

1. Internal review by Research team
2. Technical disclosure review with owners
3. Security and privacy review
4. Public release with versioned artifacts

## Coordination

### Related Work

- **Research #2**: Coordinated evaluation methodology
- **ML Track**: Model training and adaptation
- **Engine Track**: Inference optimization
- **Benchmarks Track**: Evaluation harness development

### Integration Points

- Shared evaluation fixtures across tracks
- Common metric definitions
- Unified artifact versioning
- Cross-track result validation

## Limitations and Negative Results

### Known Limitations

1. **Scope**: Results specific to evaluated task domains
2. **Temporal**: Results valid for pinned model versions only
3. **Infrastructure**: Results may vary with different hardware
4. **Workload**: Results specific to evaluated task distributions

### Negative Results Policy

All negative results will be published with:
- Clear description of what was tested
- Hypothesis that was refuted
- Measured outcomes
- Lessons learned
- Recommendations for future work

## Reproducibility

### Artifact Versioning

All evaluation artifacts are versioned:
- Model checkpoints: SHA256 content-addressed
- Evaluation fixtures: Git commit-pinned
- Configuration: YAML with checksums
- Results: JSON with metadata

### Public Evaluation Fixtures

- Task definitions: Public repository
- Test data: License-cleared subsets
- Evaluation scripts: Open source
- Results format: Standardized JSON schema

## Next Steps

1. Execute evaluation harness on customer zero deployment
2. Collect baseline measurements for all three architectures
3. Perform statistical analysis with uncertainty bounds
4. Document negative results and limitations
5. Prepare evidence-gated publication
6. Coordinate with Research #2 and related tracks
7. Submit for internal review and approval
8. Publish with versioned artifacts

## References

- Hanzo Research Go Client: `github.com/hanzoai/research`
- Evaluation Methodology: Internal documentation
- Benchmark Harness: `hanzo.ai/benchmarks`
- Model Cards: To be published upon release

---

**Status**: Framework established, awaiting evaluation execution  
**Last Updated**: 2026  
**Version**: 1.0.0-draft
