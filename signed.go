// Copyright © 2026 Hanzo AI. MIT License.

package research

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"time"
)

// HardwareClass categorizes the execution environment for benchmark reproducibility.
type HardwareClass string

const (
	HardwareCPU      HardwareClass = "cpu"
	HardwareGPU      HardwareClass = "gpu"
	HardwareTPU      HardwareClass = "tpu"
	HardwareNPU      HardwareClass = "npu"
	HardwareMobile   HardwareClass = "mobile"
	HardwareEmbedded HardwareClass = "embedded"
	HardwareCloud    HardwareClass = "cloud"
	HardwareUnknown  HardwareClass = "unknown"
)

// Valid reports whether h is a recognized hardware class.
func (h HardwareClass) Valid() bool {
	switch h {
	case HardwareCPU, HardwareGPU, HardwareTPU, HardwareNPU, HardwareMobile, HardwareEmbedded, HardwareCloud, HardwareUnknown:
		return true
	}
	return false
}

// HoldoutSplit identifies the data partition for a benchmark run.
// Training/dev/locked holdouts must be separate to prevent data leakage.
type HoldoutSplit string

const (
	SplitTraining HoldoutSplit = "training"
	SplitDev      HoldoutSplit = "dev"
	SplitTest     HoldoutSplit = "test"
	SplitLocked   HoldoutSplit = "locked"
	SplitAll      HoldoutSplit = "all"
)

// Valid reports whether s is a recognized holdout split.
func (s HoldoutSplit) Valid() bool {
	switch s {
	case SplitTraining, SplitDev, SplitTest, SplitLocked, SplitAll:
		return true
	}
	return false
}

// EngineIdentity identifies a specific engine build for signature verification.
// The hash is a content-addressed identifier of the engine binary or configuration.
type EngineIdentity struct {
	// Hash is the sha256 hash of the engine binary or configuration.
	Hash string `json:"hash"`
	// Version is the engine version string (semver or git sha).
	Version string `json:"version,omitempty"`
	// Name is the human-readable engine name.
	Name string `json:"name,omitempty"`
}

// ModelIdentity identifies a specific model/adapter for signature verification.
type ModelIdentity struct {
	// Hash is the sha256 hash of the model weights or adapter.
	Hash string `json:"hash"`
	// Quantization describes the quantization scheme (e.g., "q4_0", "f16", "int8").
	Quantization string `json:"quantization,omitempty"`
	// Adapter identifies a LoRA or other adapter if applicable.
	Adapter string `json:"adapter,omitempty"`
}

// ExecutionEnvironment captures the hardware and software context for reproducibility.
type ExecutionEnvironment struct {
	// HardwareClass categorizes the compute device.
	HardwareClass HardwareClass `json:"hardware_class"`
	// DeviceName is the specific device model (e.g., "nvidia-rtx-4090", "apple-m2").
	DeviceName string `json:"device_name,omitempty"`
	// OS is the operating system (e.g., "linux", "darwin", "windows").
	OS string `json:"os"`
	// OSVersion is the OS version string.
	OSVersion string `json:"os_version,omitempty"`
	// KernelProfile identifies the kernel or driver version if relevant.
	KernelProfile string `json:"kernel_profile,omitempty"`
	// MemoryGB is the available memory in gigabytes.
	MemoryGB float64 `json:"memory_gb,omitempty"`
}

// BenchmarkConfig captures the reproducible configuration for a benchmark run.
type BenchmarkConfig struct {
	// SuiteVersion identifies the benchmark suite version.
	SuiteVersion string `json:"suite_version"`
	// Seed is the random seed for reproducibility.
	Seed int64 `json:"seed,omitempty"`
	// Temperature is the model temperature setting.
	Temperature float64 `json:"temperature,omitempty"`
	// MaxTokens is the maximum token limit.
	MaxTokens int `json:"max_tokens,omitempty"`
	// TopP is the nucleus sampling parameter.
	TopP float64 `json:"top_p,omitempty"`
	// Extra holds additional configuration parameters.
	Extra map[string]any `json:"extra,omitempty"`
}

// SignedSubmission is a permissionless benchmark submission with cryptographic signatures.
// The submission separates artifact signature (content integrity) from execution trust
// (engine/model authenticity). Replay is rejected via nonce and timestamp.
type SignedSubmission struct {
	// Nonce is a unique identifier to prevent replay attacks.
	Nonce string `json:"nonce"`
	// Timestamp is when the submission was created (Unix seconds).
	Timestamp int64 `json:"timestamp"`
	// SuiteVersion identifies the benchmark suite.
	SuiteVersion string `json:"suite_version"`
	// Engine identifies the executing engine.
	Engine EngineIdentity `json:"engine"`
	// Model identifies the model being benchmarked.
	Model ModelIdentity `json:"model"`
	// Environment captures the execution context.
	Environment ExecutionEnvironment `json:"environment"`
	// Config captures the benchmark configuration.
	Config BenchmarkConfig `json:"config"`
	// Split identifies the holdout partition (training/dev/test/locked).
	Split HoldoutSplit `json:"split"`
	// StudyID names the research program (separate from benchmark identity).
	StudyID string `json:"study_id"`
	// BenchmarkID names the specific benchmark task.
	BenchmarkID string `json:"benchmark_id"`
	// Questions is the total number of questions in the benchmark.
	Questions int `json:"questions"`
	// Answered is the number of questions attempted.
	Answered int `json:"answered"`
	// Measures contains the scored metrics.
	Measures []Measure `json:"measures"`
	// EngineSignature is the signature over the engine identity (separate from submission).
	EngineSignature string `json:"engine_signature,omitempty"`
	// ModelSignature is the signature over the model identity (separate from submission).
	ModelSignature string `json:"model_signature,omitempty"`
	// SubmissionSignature is the signature over the entire submission.
	SubmissionSignature string `json:"submission_signature"`
	// PublicKey is the public key used for verification (ed25519, hex-encoded).
	PublicKey string `json:"public_key"`
	// Notes contains optional human-readable notes.
	Notes string `json:"notes,omitempty"`
}

// ValidateSignedSubmission enforces schema invariants on a SignedSubmission:
//  1. Required fields: nonce, timestamp, suite_version, engine hash, model hash.
//  2. StudyID and BenchmarkID must be distinct (never conflated).
//  3. Split must be a valid HoldoutSplit.
//  4. Timestamp must be within acceptable drift (±5 minutes).
//  5. Questions and Answered must be non-negative.
func ValidateSignedSubmission(s SignedSubmission) error {
	if strings.TrimSpace(s.Nonce) == "" {
		return errors.New("research: signed submission: nonce is required")
	}
	if s.Timestamp == 0 {
		return errors.New("research: signed submission: timestamp is required")
	}
	// Reject submissions older than 5 minutes to prevent replay.
	now := time.Now().Unix()
	if abs64(now-s.Timestamp) > 300 {
		return fmt.Errorf("research: signed submission: timestamp %d is outside ±5 minute window", s.Timestamp)
	}
	if strings.TrimSpace(s.SuiteVersion) == "" {
		return errors.New("research: signed submission: suite_version is required")
	}
	if strings.TrimSpace(s.Engine.Hash) == "" {
		return errors.New("research: signed submission: engine hash is required")
	}
	if !isSHA256(s.Engine.Hash) {
		return fmt.Errorf("research: signed submission: engine hash must be sha256, got %q", s.Engine.Hash)
	}
	if strings.TrimSpace(s.Model.Hash) == "" {
		return errors.New("research: signed submission: model hash is required")
	}
	if !isSHA256(s.Model.Hash) {
		return fmt.Errorf("research: signed submission: model hash must be sha256, got %q", s.Model.Hash)
	}
	if strings.TrimSpace(s.StudyID) == "" {
		return errors.New("research: signed submission: study_id is required")
	}
	if strings.TrimSpace(s.BenchmarkID) == "" {
		return errors.New("research: signed submission: benchmark_id is required")
	}
	if s.StudyID == s.BenchmarkID {
		return fmt.Errorf("research: signed submission: benchmark_id %q must be distinct from study_id %q", s.BenchmarkID, s.StudyID)
	}
	if s.Split != "" && !s.Split.Valid() {
		return fmt.Errorf("research: signed submission: invalid split %q", s.Split)
	}
	if s.Questions < 0 || s.Answered < 0 {
		return fmt.Errorf("research: signed submission: questions (%d) and answered (%d) must be non-negative", s.Questions, s.Answered)
	}
	if s.Answered > s.Questions {
		return fmt.Errorf("research: signed submission: answered (%d) exceeds questions (%d)", s.Answered, s.Questions)
	}
	if strings.TrimSpace(s.PublicKey) == "" {
		return errors.New("research: signed submission: public_key is required")
	}
	if strings.TrimSpace(s.SubmissionSignature) == "" {
		return errors.New("research: signed submission: submission_signature is required")
	}
	return nil
}

// isSHA256 reports whether s is a valid sha256 hex string (64 hex chars).
func isSHA256(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

// abs64 returns the absolute value of x.
func abs64(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

// CanonicalBytes returns the canonical JSON representation of a SignedSubmission
// for signature verification. The submission_signature field is excluded.
func (s *SignedSubmission) CanonicalBytes() ([]byte, error) {
	// Create a copy without the submission_signature for signing.
	canonical := *s
	canonical.SubmissionSignature = ""
	return encode(canonical)
}

// VerifySignature verifies the submission signature using the provided public key.
// Returns nil if valid, error otherwise.
func (s *SignedSubmission) VerifySignature() error {
	if strings.TrimSpace(s.PublicKey) == "" {
		return errors.New("research: public_key is required for verification")
	}
	if strings.TrimSpace(s.SubmissionSignature) == "" {
		return errors.New("research: submission_signature is required for verification")
	}

	// Decode the public key (hex-encoded ed25519).
	pubKeyBytes, err := hex.DecodeString(s.PublicKey)
	if err != nil {
		return fmt.Errorf("research: invalid public_key hex: %w", err)
	}
	if len(pubKeyBytes) != ed25519.PublicKeySize {
		return fmt.Errorf("research: public_key must be %d bytes (ed25519), got %d", ed25519.PublicKeySize, len(pubKeyBytes))
	}
	pubKey := ed25519.PublicKey(pubKeyBytes)

	// Decode the signature (hex-encoded).
	sigBytes, err := hex.DecodeString(s.SubmissionSignature)
	if err != nil {
		return fmt.Errorf("research: invalid submission_signature hex: %w", err)
	}
	if len(sigBytes) != ed25519.SignatureSize {
		return fmt.Errorf("research: submission_signature must be %d bytes (ed25519), got %d", ed25519.SignatureSize, len(sigBytes))
	}

	// Compute the canonical message.
	msg, err := s.CanonicalBytes()
	if err != nil {
		return fmt.Errorf("research: failed to compute canonical bytes: %w", err)
	}

	// Hash the message.
	hashed := sha256.Sum256(msg)

	// Verify the signature.
	if !ed25519.Verify(pubKey, hashed[:], sigBytes) {
		return errors.New("research: signature verification failed")
	}
	return nil
}

// SignSubmission signs a submission using the provided ed25519 private key.
// The signature is computed over the canonical JSON (excluding submission_signature).
func SignSubmission(s *SignedSubmission, privateKey ed25519.PrivateKey) error {
	// Set the public key BEFORE computing canonical bytes.
	s.PublicKey = hex.EncodeToString(privateKey.Public().(ed25519.PublicKey))

	// Compute the canonical message.
	msg, err := s.CanonicalBytes()
	if err != nil {
		return fmt.Errorf("research: failed to compute canonical bytes: %w", err)
	}

	// Hash the message.
	hashed := sha256.Sum256(msg)

	// Sign the hash.
	sig := ed25519.Sign(privateKey, hashed[:])
	s.SubmissionSignature = hex.EncodeToString(sig)

	return nil
}

// SubmitSignedSubmission posts a signed submission to /v1/research/submissions.
// The server validates the schema, verifies the signature, checks for replay,
// and rate-limits by public key.
func (c *Research) SubmitSignedSubmission(s SignedSubmission) error {
	if err := ValidateSignedSubmission(s); err != nil {
		return err
	}
	return c.do(http.MethodPost, "/v1/research/submissions", s, nil)
}

// SubmitSignedSubmissions posts multiple signed submissions in a batch.
func (c *Research) SubmitSignedSubmissions(submissions ...SignedSubmission) error {
	if len(submissions) == 0 {
		return errors.New("research: at least one submission is required")
	}
	for i, s := range submissions {
		if err := ValidateSignedSubmission(s); err != nil {
			return fmt.Errorf("research: submissions[%d]: %w", i, err)
		}
	}
	return c.do(http.MethodPost, "/v1/research/submissions", map[string]any{"submissions": submissions}, nil)
}

// OutlierFlags describes why a submission was flagged as a statistical outlier.
type OutlierFlags struct {
	// IsOutlier reports whether this submission is an outlier.
	IsOutlier bool `json:"is_outlier"`
	// Reason explains why it was flagged.
	Reason string `json:"reason,omitempty"`
	// ZScore is the number of standard deviations from the mean.
	ZScore float64 `json:"z_score,omitempty"`
	// Threshold is the z-score threshold used (typically 2.0 or 3.0).
	Threshold float64 `json:"threshold,omitempty"`
}

// FlagOutliers identifies statistical outliers in a set of submissions for a given metric.
// Returns a map from submission nonce to OutlierFlags.
func FlagOutliers(submissions []SignedSubmission, metric string, threshold float64) map[string]OutlierFlags {
	if len(submissions) == 0 || threshold <= 0 {
		return map[string]OutlierFlags{}
	}

	// Collect values for the specified metric.
	type entry struct {
		nonce string
		value float64
	}
	var values []entry
	for _, s := range submissions {
		for _, m := range s.Measures {
			if m.Metric == metric {
				values = append(values, entry{nonce: s.Nonce, value: m.Value})
				break
			}
		}
	}

	if len(values) < 3 {
		// Need at least 3 samples for meaningful outlier detection.
		return map[string]OutlierFlags{}
	}

	// Compute mean and standard deviation.
	var sum, sumSq float64
	for _, v := range values {
		sum += v.value
		sumSq += v.value * v.value
	}
	n := float64(len(values))
	mean := sum / n
	variance := (sumSq / n) - (mean * mean)
	if variance < 0 {
		variance = 0 // Numerical stability.
	}
	stddev := math.Sqrt(variance)

	if stddev == 0 {
		// All values are identical; no outliers.
		return map[string]OutlierFlags{}
	}

	// Flag outliers.
	result := make(map[string]OutlierFlags)
	for _, v := range values {
		z := (v.value - mean) / stddev
		if math.Abs(z) > threshold {
			result[v.nonce] = OutlierFlags{
				IsOutlier: true,
				Reason:    fmt.Sprintf("z-score %.2f exceeds threshold %.2f", z, threshold),
				ZScore:    z,
				Threshold: threshold,
			}
		}
	}
	return result
}
