// Copyright © 2026 Hanzo AI. MIT License.

package research

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// fakeSHA256 returns a deterministic 64-char hex string for testing.
func fakeSHA256(seed byte) string {
	b := make([]byte, 32)
	for i := range b {
		b[i] = seed + byte(i)
	}
	return hexEncode(b)
}

func hexEncode(b []byte) string {
	const hextable = "0123456789abcdef"
	s := make([]byte, len(b)*2)
	for i, v := range b {
		s[i*2] = hextable[v>>4]
		s[i*2+1] = hextable[v&0x0f]
	}
	return string(s)
}

// newTestSubmission creates a valid SignedSubmission for testing.
func newTestSubmission() SignedSubmission {
	return SignedSubmission{
		Nonce:        "test-nonce-001",
		Timestamp:    time.Now().Unix(),
		SuiteVersion: "zen7-bench-v1.2",
		Engine: EngineIdentity{
			Hash:    fakeSHA256(0x01),
			Version: "1.0.0",
			Name:    "test-engine",
		},
		Model: ModelIdentity{
			Hash:         fakeSHA256(0x02),
			Quantization: "q4_0",
		},
		Environment: ExecutionEnvironment{
			HardwareClass: HardwareGPU,
			DeviceName:    "nvidia-rtx-4090",
			OS:            "linux",
			OSVersion:     "6.1.0",
		},
		Config: BenchmarkConfig{
			SuiteVersion: "zen7-bench-v1.2",
			Seed:         42,
			Temperature:  0.0,
		},
		Split:       SplitTest,
		StudyID:     "zen7-stage2-nullspace-stem-surgery",
		BenchmarkID: "zen.aime_2025",
		Questions:   30,
		Answered:    30,
		Measures: []Measure{
			{Category: "all", Metric: "accuracy_pct", Value: 90.0, N: 30, Of: 30},
		},
		PublicKey:             "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		SubmissionSignature:   "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
	}
}

// TestSignedSubmissionSchemaValidation proves the schema validator rejects
// malformed submissions: missing nonce, bad hashes, conflated IDs, expired timestamps.
func TestSignedSubmissionSchemaValidation(t *testing.T) {
	// Missing nonce.
	s := newTestSubmission()
	s.Nonce = ""
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "nonce") {
		t.Fatalf("expected nonce error, got: %v", err)
	}

	// Missing timestamp.
	s = newTestSubmission()
	s.Timestamp = 0
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "timestamp") {
		t.Fatalf("expected timestamp error, got: %v", err)
	}

	// Expired timestamp (older than 5 minutes).
	s = newTestSubmission()
	s.Timestamp = time.Now().Unix() - 600
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "outside") {
		t.Fatalf("expected replay error, got: %v", err)
	}

	// Missing suite version.
	s = newTestSubmission()
	s.SuiteVersion = ""
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "suite_version") {
		t.Fatalf("expected suite_version error, got: %v", err)
	}

	// Invalid engine hash (not sha256).
	s = newTestSubmission()
	s.Engine.Hash = "not-a-hash"
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "engine hash") {
		t.Fatalf("expected engine hash error, got: %v", err)
	}

	// Missing model hash.
	s = newTestSubmission()
	s.Model.Hash = ""
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "model hash") {
		t.Fatalf("expected model hash error, got: %v", err)
	}

	// Conflated study_id and benchmark_id.
	s = newTestSubmission()
	s.BenchmarkID = s.StudyID
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "distinct") {
		t.Fatalf("expected distinct error, got: %v", err)
	}

	// Invalid split.
	s = newTestSubmission()
	s.Split = HoldoutSplit("invalid")
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "invalid split") {
		t.Fatalf("expected split error, got: %v", err)
	}

	// Answered > Questions.
	s = newTestSubmission()
	s.Questions = 10
	s.Answered = 20
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("expected exceeds error, got: %v", err)
	}

	// Missing public key.
	s = newTestSubmission()
	s.PublicKey = ""
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "public_key") {
		t.Fatalf("expected public_key error, got: %v", err)
	}

	// Missing signature.
	s = newTestSubmission()
	s.SubmissionSignature = ""
	if err := ValidateSignedSubmission(s); err == nil || !strings.Contains(err.Error(), "submission_signature") {
		t.Fatalf("expected signature error, got: %v", err)
	}
}

// TestSignAndVerifySubmission proves the full sign/verify round-trip:
// a valid signature passes, a tampered submission fails.
func TestSignAndVerifySubmission(t *testing.T) {
	_, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}

	s := newTestSubmission()
	if err := SignSubmission(&s, priv); err != nil {
		t.Fatalf("SignSubmission: %v", err)
	}

	// Public key and signature should be set.
	if s.PublicKey == "" || s.SubmissionSignature == "" {
		t.Fatal("expected public key and signature to be set")
	}

	// Verify should pass.
	if err := s.VerifySignature(); err != nil {
		t.Fatalf("VerifySignature: %v", err)
	}

	// Tamper with the submission (change a measure value).
	s.Measures[0].Value = 99.9
	if err := s.VerifySignature(); err == nil {
		t.Fatal("expected tampered submission to fail verification")
	}

	// Verify with wrong key should fail.
	s2 := newTestSubmission()
	if err := SignSubmission(&s2, priv); err != nil {
		t.Fatal(err)
	}
	// Use a different key.
	_, priv2, _ := ed25519.GenerateKey(nil)
	// Re-sign with priv2 but keep original public key.
	msg, _ := s2.CanonicalBytes()
	hashed := sha256.Sum256(msg)
	sig := ed25519.Sign(priv2, hashed[:])
	s2.SubmissionSignature = hexEncode(sig[:])
	if err := s2.VerifySignature(); err == nil {
		t.Fatal("expected wrong key to fail verification")
	}
}

// TestHardwareClassAndSplitValidity proves the enum validators.
func TestHardwareClassAndSplitValidity(t *testing.T) {
	for _, h := range []HardwareClass{HardwareCPU, HardwareGPU, HardwareTPU, HardwareNPU, HardwareMobile, HardwareEmbedded, HardwareCloud, HardwareUnknown} {
		if !h.Valid() {
			t.Fatalf("expected %q to be valid", h)
		}
	}
	if HardwareClass("quantum").Valid() {
		t.Fatal("expected quantum to be invalid")
	}

	for _, s := range []HoldoutSplit{SplitTraining, SplitDev, SplitTest, SplitLocked, SplitAll} {
		if !s.Valid() {
			t.Fatalf("expected %q to be valid", s)
		}
	}
	if HoldoutSplit("validation").Valid() {
		t.Fatal("expected validation to be invalid")
	}
}

// TestFlagOutliers proves outlier detection flags extreme values.
func TestFlagOutliers(t *testing.T) {
	// Create 5 submissions with similar values and one outlier.
	subs := make([]SignedSubmission, 6)
	for i := 0; i < 5; i++ {
		subs[i] = newTestSubmission()
		subs[i].Nonce = strings.Repeat("n", i+1)
		subs[i].Measures = []Measure{{Metric: "accuracy", Value: 90.0}}
	}
	// Add an outlier.
	subs[5] = newTestSubmission()
	subs[5].Nonce = "outlier"
	subs[5].Measures = []Measure{{Metric: "accuracy", Value: 20.0}}

	outliers := FlagOutliers(subs, "accuracy", 2.0)
	if !outliers["outlier"].IsOutlier {
		t.Fatal("expected outlier to be flagged")
	}
	if outliers["n"].IsOutlier {
		t.Fatal("expected normal submission not to be flagged")
	}
}

// TestSubmitSignedSubmissionEndpoint proves the client posts to the correct endpoint.
func TestSubmitSignedSubmissionEndpoint(t *testing.T) {
	var received SignedSubmission
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/research/submissions" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&received); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := New(Config{Base: srv.URL, Key: "hk-test", Project: "zen7"})
	_, priv, _ := ed25519.GenerateKey(nil)

	s := newTestSubmission()
	if err := SignSubmission(&s, priv); err != nil {
		t.Fatal(err)
	}

	if err := c.SubmitSignedSubmission(s); err != nil {
		t.Fatalf("SubmitSignedSubmission: %v", err)
	}

	if received.Nonce != s.Nonce {
		t.Fatalf("expected nonce %q, got %q", s.Nonce, received.Nonce)
	}
	if received.StudyID != s.StudyID {
		t.Fatalf("expected study_id %q, got %q", s.StudyID, received.StudyID)
	}
	if received.BenchmarkID != s.BenchmarkID {
		t.Fatalf("expected benchmark_id %q, got %q", s.BenchmarkID, received.BenchmarkID)
	}
}

// TestSignedSubmissionNoPrivatePrompts proves the schema does not include
// private prompts or serial numbers by default.
func TestSignedSubmissionNoPrivatePrompts(t *testing.T) {
	s := newTestSubmission()
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	payload := string(raw)

	// Ensure no prompt fields leak.
	for _, forbidden := range []string{"prompt", "serial", "secret", "password", "api_key"} {
		if strings.Contains(strings.ToLower(payload), forbidden) {
			t.Fatalf("submission contains forbidden field %q: %s", forbidden, payload)
		}
	}
}

// TestIsSHA256 proves the hash validator.
func TestIsSHA256(t *testing.T) {
	valid := fakeSHA256(0x00)
	if !isSHA256(valid) {
		t.Fatalf("expected %q to be valid sha256", valid)
	}
	if isSHA256("short") {
		t.Fatal("expected short string to be invalid")
	}
	if isSHA256(strings.Repeat("g", 64)) {
		t.Fatal("expected non-hex to be invalid")
	}
	if isSHA256("") {
		t.Fatal("expected empty to be invalid")
	}
}
