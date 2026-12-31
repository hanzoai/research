package main

import (
	"fmt"
	"os"

	"github.com/hanzoai/research/plugin/research"
	_ "hanzo.ai/cloud/runtime"
	"hanzo.ai/cloud/sdk"
)

// Standalone entry for the research plugin.
//
// This is the app's OWN composition root: it links only its own subsystem and
// the cloud request tier, never the whole fleet, so the build is this one app
// and not the fused host binary. The light host loads it as a plugin; run
// directly it serves standalone. Its OpenAPI subset comes from `research describe`.
func main() {
	if err := cloud.Listen([]cloud.Plugin{{
		Name:     "research",
		Price:    cloud.Free,
		Use:      research.Use,
		Shutdown: cloud.CtxShutdown(research.Shutdown),
	}}, []string{"research"}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
