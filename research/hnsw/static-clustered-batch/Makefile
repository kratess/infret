RESEARCH_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
MPLCONFIGDIR ?= /tmp/matplotlib-infret

SIZE ?= 100000
DIM ?= 1024
DISTANCE ?= cosine
SEED ?= 42
SEGMENTS ?= 8
CLUSTERS ?= 8
K ?= 1
MIN_RECALL ?= 80

.PHONY: all run plot

all: run plot

run:
	cargo run --release -p benchmarks --bin hnsw_static_clustered_batch_benchmark -- \
		--size $(SIZE) \
		--dim $(DIM) \
		--distance $(DISTANCE) \
		--seed $(SEED) \
		--segments $(SEGMENTS) \
		--clusters $(CLUSTERS) \
		--k $(K) \
		--min-recall $(MIN_RECALL) \
		--output-dir $(RESEARCH_DIR)

plot:
	MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(RESEARCH_DIR)/plot_comparison.py \
		--comparison $(RESEARCH_DIR)/comparison.csv \
		--rank-summary $(RESEARCH_DIR)/cluster_rank_summary.csv \
		--output-dir $(RESEARCH_DIR)
