REPO_ROOT := $(abspath ../../..)
HNSW_MAKE_DIR := $(REPO_ROOT)/benchmarks/src/ann/hnsw
RESULTS_DIR := $(CURDIR)

RUNS ?= 10
DATASET_SIZE ?= 100000
SEGMENTS ?= 1
DISTANCE ?= cosine
OUTPUT_BASENAME ?= m8_100k

M ?= 8
EF_CONSTRUCTION ?= 64
DEF_NEIGHBOURS = $(M)
MAX_NEIGHBOURS = $(shell expr $(M) \* 2)
MAX_NEIGHBOURS_LEVEL0 = $(shell expr $(M) \* 4)
LEVEL_MULTIPLIER ?= null
EF_SEARCH ?= 32
QUERIES ?= all
K ?= 1
BASELINE ?= false

COMBINED_CSV := $(RESULTS_DIR)/$(OUTPUT_BASENAME)_combined.csv

.PHONY: all clean custom-search-multiple

all: custom-search-multiple

custom-search-multiple:
	rm -f $(COMBINED_CSV)
	for run in $$(seq 0 $$(($(RUNS) - 1))); do \
		seed=$$(od -An -N8 -tu8 /dev/urandom | tr -d ' '); \
		output_name=$(OUTPUT_BASENAME)_seed$$seed; \
		echo "[multiple-builds] m=$(M) def=$(DEF_NEIGHBOURS) max=$(MAX_NEIGHBOURS) level0=$(MAX_NEIGHBOURS_LEVEL0) efconstruction=$(EF_CONSTRUCTION) efsearch=$(EF_SEARCH)"; \
		$(MAKE) -C $(HNSW_MAKE_DIR) custom-search \
			OUTPUT_DIR=$(RESULTS_DIR) \
			CUSTOM_OUTPUT_NAME=$$output_name \
			CUSTOM_SIZES=$(DATASET_SIZE) \
			CUSTOM_SEGMENTS=$(SEGMENTS) \
			CUSTOM_DISTANCE=$(DISTANCE) \
			CUSTOM_SEED=$$seed \
			CUSTOM_EF_CONSTRUCTION=$(EF_CONSTRUCTION) \
			CUSTOM_DEF_NEIGHBOURS=$(DEF_NEIGHBOURS) \
			CUSTOM_MAX_NEIGHBOURS=$(MAX_NEIGHBOURS) \
			CUSTOM_MAX_NEIGHBOURS_LEVEL0=$(MAX_NEIGHBOURS_LEVEL0) \
			CUSTOM_LEVEL_MULTIPLIER=$(LEVEL_MULTIPLIER) \
			CUSTOM_EF_SEARCH=$(EF_SEARCH) \
			CUSTOM_QUERIES=$(QUERIES) \
			CUSTOM_K=$(K) \
			CUSTOM_BASELINE=$(BASELINE); \
		csv_file=$(RESULTS_DIR)/search_$${output_name}_$(SEGMENTS).csv; \
		if [ ! -f $$csv_file ]; then \
			case "$(MAKEFLAGS)" in \
				*n*) echo "[multiple-builds] dry-run: skipping combine for $$csv_file"; continue ;; \
				*) echo "[multiple-builds] missing expected CSV: $$csv_file" >&2; exit 1 ;; \
			esac; \
		fi; \
		if [ $$run -eq 0 ]; then \
			cp $$csv_file $(COMBINED_CSV); \
		else \
			tail -n +2 $$csv_file >> $(COMBINED_CSV); \
		fi; \
	done

clean:
	rm -f $(RESULTS_DIR)/search_$(OUTPUT_BASENAME)_seed*_$(SEGMENTS).csv
	rm -f $(RESULTS_DIR)/search_baseline_$(OUTPUT_BASENAME)_seed*_$(SEGMENTS).csv
	rm -f $(COMBINED_CSV)
