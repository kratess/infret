HNSW_BENCH_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
SCRIPTS_DIR := $(HNSW_BENCH_DIR)scripts

OUTPUT_DIR ?= $(HNSW_BENCH_DIR)results
PLOTS_DIR ?= $(HNSW_BENCH_DIR)plots
MPLCONFIGDIR ?= /tmp/matplotlib-infret
TMP_OUTPUT_DIR ?= /tmp/infret-hnsw-distance

SEGMENT_DATASET_SIZES = case $$segments in \
	*) echo 1000,10000,100000 ;; \
esac

INSERT_EF_CONSTRUCTION_VALUES ?= 8,16,24,32,48,64
INSERT_M_VALUES ?= 4,8,12,16
INSERT_DISTANCE_VALUES ?= cosine dot euclidean manhattan

SEARCH_EF_CONSTRUCTION_VALUES ?= 8,16,24,32,48,64
SEARCH_EF_SEARCH_VALUES ?= 8,16,24,32,48,64
SEARCH_M_VALUES ?= 4,8,12,16

DIM ?= 1024
SEED ?= 42
INSERT_SEGMENTS ?= 1 8
SEARCH_SEGMENTS ?= 1 8
DISTANCE ?= cosine

INSERT_EF_CONSTRUCTION ?= 64
INSERT_DEF_NEIGHBOURS ?= 8
INSERT_MAX_NEIGHBOURS ?= 16
INSERT_MAX_NEIGHBOURS_LEVEL0 ?= 32
INSERT_LEVEL_MULTIPLIER ?= null
INSERT_EXTEND_CANDIDATES ?= false
INSERT_KEEP_PRUNED_CONNECTIONS ?= false
INSERT_BASELINE ?= true
MAX_REPEATS ?= 3
MAX_SECONDS ?= 10

SEARCH_EF_CONSTRUCTION ?= 64
SEARCH_DEF_NEIGHBOURS ?= 8
SEARCH_MAX_NEIGHBOURS ?= 16
SEARCH_MAX_NEIGHBOURS_LEVEL0 ?= 32
SEARCH_LEVEL_MULTIPLIER ?= null
SEARCH_EXTEND_CANDIDATES ?= false
SEARCH_KEEP_PRUNED_CONNECTIONS ?= false
SEARCH_BASELINE ?= true
QUERIES ?= all
K ?= 1
EF_SEARCH ?= 32
BENCHMARK_SEGMENTS = $(sort $(INSERT_SEGMENTS) $(SEARCH_SEGMENTS))

CUSTOM_SIZES ?= 1000,10000,100000
CUSTOM_DIM ?= $(DIM)
CUSTOM_DISTANCE ?= $(DISTANCE)
CUSTOM_SEGMENTS ?= 1
CUSTOM_SEED ?= $(SEED)
CUSTOM_OUTPUT_NAME ?= custom
CUSTOM_EF_CONSTRUCTION ?= 64
CUSTOM_DEF_NEIGHBOURS ?= 8
CUSTOM_MAX_NEIGHBOURS ?= 16
CUSTOM_MAX_NEIGHBOURS_LEVEL0 ?= 32
CUSTOM_LEVEL_MULTIPLIER ?= null
CUSTOM_EXTEND_CANDIDATES ?= false
CUSTOM_KEEP_PRUNED_CONNECTIONS ?= false
CUSTOM_MAX_REPEATS ?= $(MAX_REPEATS)
CUSTOM_MAX_SECONDS ?= $(MAX_SECONDS)
CUSTOM_BASELINE ?= true
CUSTOM_QUERIES ?= $(QUERIES)
CUSTOM_K ?= $(K)
CUSTOM_EF_SEARCH ?= $(EF_SEARCH)

CLUSTERED_SIZES ?= $(CUSTOM_SIZES)
CLUSTERED_DIM ?= $(DIM)
CLUSTERED_DISTANCE ?= $(DISTANCE)
CLUSTERED_SEED ?= $(SEED)
CLUSTERED_OUTPUT_NAME ?= clustered
CLUSTERED_CLUSTERS ?= 8
CLUSTERED_EF_CONSTRUCTION ?= $(CUSTOM_EF_CONSTRUCTION)
CLUSTERED_DEF_NEIGHBOURS ?= $(CUSTOM_DEF_NEIGHBOURS)
CLUSTERED_MAX_NEIGHBOURS ?= $(CUSTOM_MAX_NEIGHBOURS)
CLUSTERED_MAX_NEIGHBOURS_LEVEL0 ?= $(CUSTOM_MAX_NEIGHBOURS_LEVEL0)
CLUSTERED_LEVEL_MULTIPLIER ?= $(CUSTOM_LEVEL_MULTIPLIER)
CLUSTERED_EXTEND_CANDIDATES ?= false
CLUSTERED_KEEP_PRUNED_CONNECTIONS ?= false
CLUSTERED_K ?= $(K)
CLUSTERED_EF_SEARCH ?= $(EF_SEARCH)

INSERT_BOOL_FLAGS = \
	$(if $(filter true,$(INSERT_EXTEND_CANDIDATES)),--extend-candidates) \
	$(if $(filter true,$(INSERT_KEEP_PRUNED_CONNECTIONS)),--keep-pruned-connections)

INSERT_LEVEL_MULTIPLIER_FLAG = \
	$(if $(filter-out null,$(strip $(INSERT_LEVEL_MULTIPLIER))),--level-multiplier $(INSERT_LEVEL_MULTIPLIER))

SEARCH_BOOL_FLAGS = \
	$(if $(filter true,$(SEARCH_EXTEND_CANDIDATES)),--extend-candidates) \
	$(if $(filter true,$(SEARCH_KEEP_PRUNED_CONNECTIONS)),--keep-pruned-connections) \
	$(if $(filter true,$(SEARCH_BASELINE)),--baseline)

SEARCH_LEVEL_MULTIPLIER_FLAG = \
	$(if $(filter-out null,$(strip $(SEARCH_LEVEL_MULTIPLIER))),--level-multiplier $(SEARCH_LEVEL_MULTIPLIER))

CUSTOM_BOOL_FLAGS = \
	$(if $(filter true,$(CUSTOM_EXTEND_CANDIDATES)),--extend-candidates) \
	$(if $(filter true,$(CUSTOM_KEEP_PRUNED_CONNECTIONS)),--keep-pruned-connections)

CUSTOM_LEVEL_MULTIPLIER_FLAG = \
	$(if $(filter-out null,$(strip $(CUSTOM_LEVEL_MULTIPLIER))),--level-multiplier $(CUSTOM_LEVEL_MULTIPLIER))

CLUSTERED_BOOL_FLAGS = \
	$(if $(filter true,$(CLUSTERED_EXTEND_CANDIDATES)),--extend-candidates) \
	$(if $(filter true,$(CLUSTERED_KEEP_PRUNED_CONNECTIONS)),--keep-pruned-connections)

CLUSTERED_LEVEL_MULTIPLIER_FLAG = \
	$(if $(filter-out null,$(strip $(CLUSTERED_LEVEL_MULTIPLIER))),--level-multiplier $(CLUSTERED_LEVEL_MULTIPLIER))

.PHONY: all insert-all search-all plot-all plot-insert-all plot-search-all \
	clustered-search plot-clustered-search \
	insert-distance plot-insert-distance \
	plot-insert-ef-construction plot-insert-m \
	plot-search-ef-construction plot-search-ef-search plot-search-m \
	insert-ef-construction insert-m \
	search-ef-construction search-ef-search search-m \
	custom-insert custom-search benchmark-suite

all: benchmark-suite insert-distance plot-all

insert-all: benchmark-suite plot-insert-all insert-distance

search-all: benchmark-suite plot-search-all

plot-all: plot-insert-all plot-search-all

plot-insert-all: plot-insert-ef-construction plot-insert-m plot-insert-distance

plot-search-all: plot-search-ef-construction plot-search-ef-search plot-search-m

benchmark-suite:
	for segments in $(BENCHMARK_SEGMENTS); do \
		sizes=$$($(SEGMENT_DATASET_SIZES)); \
		query_count="$(QUERIES)"; \
		if [ "$$query_count" = "all" ]; then \
			query_count=$$(printf '%s\n' "$$sizes" | tr ',' '\n' | sort -nr | head -n1); \
		fi; \
		echo "[benchmark-suite] segments=$$segments sizes=$$sizes queries=$$query_count distance=$(DISTANCE) seed=$(SEED)"; \
		cargo run --release -p benchmarks --bin hnsw_benchmark_suite -- \
			--sizes $$sizes \
			--dim $(DIM) \
			--distance $(DISTANCE) \
			--insert-efconstruction-values $(INSERT_EF_CONSTRUCTION_VALUES) \
			--insert-m-values $(INSERT_M_VALUES) \
			--search-efconstruction-values $(SEARCH_EF_CONSTRUCTION_VALUES) \
			--search-efsearch-values $(SEARCH_EF_SEARCH_VALUES) \
			--search-m-values $(SEARCH_M_VALUES) \
			--ef-construction $(INSERT_EF_CONSTRUCTION) \
			--def-neighbours $(INSERT_DEF_NEIGHBOURS) \
			--max-neighbours $(INSERT_MAX_NEIGHBOURS) \
			--max-neighbours-level0 $(INSERT_MAX_NEIGHBOURS_LEVEL0) \
			$(INSERT_LEVEL_MULTIPLIER_FLAG) \
			$(INSERT_BOOL_FLAGS) \
			--search-def-neighbours $(SEARCH_DEF_NEIGHBOURS) \
			--search-max-neighbours $(SEARCH_MAX_NEIGHBOURS) \
			--search-max-neighbours-level0 $(SEARCH_MAX_NEIGHBOURS_LEVEL0) \
			$(SEARCH_LEVEL_MULTIPLIER_FLAG) \
			$(if $(filter true,$(SEARCH_EXTEND_CANDIDATES)),--search-extend-candidates) \
			$(if $(filter true,$(SEARCH_KEEP_PRUNED_CONNECTIONS)),--search-keep-pruned-connections) \
			--segments $$segments \
			--seed $(SEED) \
			--output-dir $(OUTPUT_DIR) \
			--max-repeats $(MAX_REPEATS) \
			--max-seconds $(MAX_SECONDS) \
			--insert-baseline $(INSERT_BASELINE) \
			--search-baseline $(SEARCH_BASELINE) \
			--queries $$query_count \
			--k $(K) \
			--ef-search $(EF_SEARCH); \
	done

insert-ef-construction: benchmark-suite
	$(MAKE) plot-insert-ef-construction

insert-m: benchmark-suite
	$(MAKE) plot-insert-m

search-ef-construction: benchmark-suite
	$(MAKE) plot-search-ef-construction

search-ef-search: benchmark-suite
	$(MAKE) plot-search-ef-search

search-m: benchmark-suite
	$(MAKE) plot-search-m

insert-distance:
	rm -rf $(TMP_OUTPUT_DIR)
	for segments in $(INSERT_SEGMENTS); do \
		sizes=$$($(SEGMENT_DATASET_SIZES)); \
		for distance in $(INSERT_DISTANCE_VALUES); do \
			echo "[insert-distance] segments=$$segments distance=$$distance sizes=$$sizes seed=$(SEED)"; \
			mkdir -p $(TMP_OUTPUT_DIR)/$$distance; \
			cargo run --release -p benchmarks --bin hnsw_insert_benchmark -- \
				--sweep ef_construction \
				--values $(INSERT_EF_CONSTRUCTION) \
				--sizes $$sizes \
				--dim $(DIM) \
				--distance $$distance \
				--ef-construction $(INSERT_EF_CONSTRUCTION) \
				--def-neighbours $(INSERT_DEF_NEIGHBOURS) \
				--max-neighbours $(INSERT_MAX_NEIGHBOURS) \
				--max-neighbours-level0 $(INSERT_MAX_NEIGHBOURS_LEVEL0) \
				$(INSERT_LEVEL_MULTIPLIER_FLAG) \
				$(INSERT_BOOL_FLAGS) \
				--segments $$segments \
				--seed $(SEED) \
				--output-dir $(TMP_OUTPUT_DIR)/$$distance \
				--max-repeats $(MAX_REPEATS) \
				--max-seconds $(MAX_SECONDS); \
		done; \
	done
	for segments in $(INSERT_SEGMENTS); do \
		echo "[insert-distance] merging segments=$$segments -> $(OUTPUT_DIR)/insert_distance_$$segments.csv"; \
		python3 $(SCRIPTS_DIR)/merge_csvs.py \
			--output $(OUTPUT_DIR)/insert_distance_$$segments.csv \
			--inputs $(foreach distance,$(INSERT_DISTANCE_VALUES),$(TMP_OUTPUT_DIR)/$(distance)/insert_efconstruction_$$segments.csv); \
		echo "[plot-insert-distance] segments=$$segments -> $(PLOTS_DIR)/insert_distance_$$segments.png"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_insert_distance.py \
			--input $(OUTPUT_DIR)/insert_distance_$$segments.csv \
			--output $(PLOTS_DIR)/insert_distance_$$segments.png; \
	done
	rm -rf $(TMP_OUTPUT_DIR)

plot-insert-ef-construction:
	for segments in $(INSERT_SEGMENTS); do \
		echo "[plot-insert-efconstruction] segments=$$segments input=$(OUTPUT_DIR)/insert_efconstruction_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_insert_times.py \
			--input $(OUTPUT_DIR)/insert_efconstruction_$$segments.csv \
			$(if $(filter true,$(INSERT_BASELINE)),--baseline $(OUTPUT_DIR)/insert_baseline_$$segments.csv) \
			--output $(PLOTS_DIR)/insert_efconstruction_$$segments.png; \
	done

plot-insert-m:
	for segments in $(INSERT_SEGMENTS); do \
		echo "[plot-insert-m] segments=$$segments input=$(OUTPUT_DIR)/insert_m_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_insert_times.py \
			--input $(OUTPUT_DIR)/insert_m_$$segments.csv \
			$(if $(filter true,$(INSERT_BASELINE)),--baseline $(OUTPUT_DIR)/insert_baseline_$$segments.csv) \
			--output $(PLOTS_DIR)/insert_m_$$segments.png; \
	done

plot-insert-distance:
	for segments in $(INSERT_SEGMENTS); do \
		echo "[plot-insert-distance] segments=$$segments input=$(OUTPUT_DIR)/insert_distance_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_insert_distance.py \
			--input $(OUTPUT_DIR)/insert_distance_$$segments.csv \
			--output $(PLOTS_DIR)/insert_distance_$$segments.png; \
	done

plot-search-ef-construction:
	for segments in $(SEARCH_SEGMENTS); do \
		echo "[plot-search-efconstruction] segments=$$segments input=$(OUTPUT_DIR)/search_efconstruction_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_search_recall_qps.py \
			--input $(OUTPUT_DIR)/search_efconstruction_$$segments.csv \
			$(if $(filter true,$(SEARCH_BASELINE)),--baseline $(OUTPUT_DIR)/search_baseline_$$segments.csv) \
			--output $(PLOTS_DIR)/search_efconstruction_$$segments.png; \
	done

plot-search-ef-search:
	for segments in $(SEARCH_SEGMENTS); do \
		echo "[plot-search-efsearch] segments=$$segments input=$(OUTPUT_DIR)/search_efsearch_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_search_recall_qps.py \
			--input $(OUTPUT_DIR)/search_efsearch_$$segments.csv \
			$(if $(filter true,$(SEARCH_BASELINE)),--baseline $(OUTPUT_DIR)/search_baseline_$$segments.csv) \
			--output $(PLOTS_DIR)/search_efsearch_$$segments.png; \
	done

plot-search-m:
	for segments in $(SEARCH_SEGMENTS); do \
		echo "[plot-search-m] segments=$$segments input=$(OUTPUT_DIR)/search_m_$$segments.csv"; \
		MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_search_recall_qps.py \
			--input $(OUTPUT_DIR)/search_m_$$segments.csv \
			$(if $(filter true,$(SEARCH_BASELINE)),--baseline $(OUTPUT_DIR)/search_baseline_$$segments.csv) \
			--output $(PLOTS_DIR)/search_m_$$segments.png; \
	done

custom-insert:
	echo "[custom-insert] output=$(CUSTOM_OUTPUT_NAME) segments=$(CUSTOM_SEGMENTS) sizes=$(CUSTOM_SIZES) seed=$(CUSTOM_SEED)"; \
	cargo run --release -p benchmarks --bin hnsw_custom_benchmark -- insert \
		--sizes $(CUSTOM_SIZES) \
		--dim $(CUSTOM_DIM) \
		--distance $(CUSTOM_DISTANCE) \
		--ef-construction $(CUSTOM_EF_CONSTRUCTION) \
		--def-neighbours $(CUSTOM_DEF_NEIGHBOURS) \
		--max-neighbours $(CUSTOM_MAX_NEIGHBOURS) \
		--max-neighbours-level0 $(CUSTOM_MAX_NEIGHBOURS_LEVEL0) \
		$(CUSTOM_LEVEL_MULTIPLIER_FLAG) \
		$(CUSTOM_BOOL_FLAGS) \
		--segments $(CUSTOM_SEGMENTS) \
		--seed $(CUSTOM_SEED) \
		--output-dir $(OUTPUT_DIR) \
		--output-name $(CUSTOM_OUTPUT_NAME) \
		--max-repeats $(CUSTOM_MAX_REPEATS) \
		--max-seconds $(CUSTOM_MAX_SECONDS)

custom-search:
	query_count="$(CUSTOM_QUERIES)"; \
	if [ "$$query_count" = "all" ]; then \
		query_count=$$(printf '%s\n' "$(CUSTOM_SIZES)" | tr ',' '\n' | sort -nr | head -n1); \
	fi; \
	echo "[custom-search] output=$(CUSTOM_OUTPUT_NAME) segments=$(CUSTOM_SEGMENTS) sizes=$(CUSTOM_SIZES) queries=$$query_count seed=$(CUSTOM_SEED)"; \
	cargo run --release -p benchmarks --bin hnsw_custom_benchmark -- search \
		--sizes $(CUSTOM_SIZES) \
		--dim $(CUSTOM_DIM) \
		--distance $(CUSTOM_DISTANCE) \
		--ef-construction $(CUSTOM_EF_CONSTRUCTION) \
		--def-neighbours $(CUSTOM_DEF_NEIGHBOURS) \
		--max-neighbours $(CUSTOM_MAX_NEIGHBOURS) \
		--max-neighbours-level0 $(CUSTOM_MAX_NEIGHBOURS_LEVEL0) \
		$(CUSTOM_LEVEL_MULTIPLIER_FLAG) \
		$(CUSTOM_BOOL_FLAGS) \
		--segments $(CUSTOM_SEGMENTS) \
		--seed $(CUSTOM_SEED) \
		--output-dir $(OUTPUT_DIR) \
		--output-name $(CUSTOM_OUTPUT_NAME) \
		--baseline $(CUSTOM_BASELINE) \
		--queries $$query_count \
		--k $(CUSTOM_K) \
		--ef-search $(CUSTOM_EF_SEARCH)

clustered-search:
	echo "[clustered-search] output=$(CLUSTERED_OUTPUT_NAME) clusters=$(CLUSTERED_CLUSTERS) sizes=$(CLUSTERED_SIZES) seed=$(CLUSTERED_SEED)"; \
	cargo run --release -p benchmarks --bin hnsw_clustered_search_benchmark -- \
		--sizes $(CLUSTERED_SIZES) \
		--dim $(CLUSTERED_DIM) \
		--distance $(CLUSTERED_DISTANCE) \
		--ef-construction $(CLUSTERED_EF_CONSTRUCTION) \
		--def-neighbours $(CLUSTERED_DEF_NEIGHBOURS) \
		--max-neighbours $(CLUSTERED_MAX_NEIGHBOURS) \
		--max-neighbours-level0 $(CLUSTERED_MAX_NEIGHBOURS_LEVEL0) \
		$(CLUSTERED_LEVEL_MULTIPLIER_FLAG) \
		$(CLUSTERED_BOOL_FLAGS) \
		--clusters $(CLUSTERED_CLUSTERS) \
		--seed $(CLUSTERED_SEED) \
		--output-dir $(OUTPUT_DIR) \
		--output-name $(CLUSTERED_OUTPUT_NAME) \
		--k $(CLUSTERED_K) \
		--ef-search $(CLUSTERED_EF_SEARCH)

plot-clustered-search:
	echo "[plot-clustered-search] input=$(OUTPUT_DIR)/clustered_search_$(CLUSTERED_OUTPUT_NAME)_summary.csv"; \
	MPLCONFIGDIR=$(MPLCONFIGDIR) python3 $(SCRIPTS_DIR)/plot_clustered_winner_rank.py \
		--input $(OUTPUT_DIR)/clustered_search_$(CLUSTERED_OUTPUT_NAME)_summary.csv \
		--output $(PLOTS_DIR)/clustered_search_$(CLUSTERED_OUTPUT_NAME)_winner_rank.png
