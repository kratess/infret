use std::{
    error::Error,
    fs,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, Subcommand, ValueEnum};
use hnsw::{Distance, Hnsw, HnswEntry, HnswParams};

#[path = "../dataset.rs"]
mod dataset;

#[path = "../greedy_search.rs"]
mod greedy_search;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliDistance {
    #[value(name = "cosine")]
    Cosine,
    #[value(name = "dot")]
    Dot,
    #[value(name = "euclidean")]
    Euclidean,
    #[value(name = "manhattan")]
    Manhattan,
}

impl From<CliDistance> for Distance {
    fn from(distance: CliDistance) -> Self {
        match distance {
            CliDistance::Cosine => Distance::CosineSimilarity,
            CliDistance::Dot => Distance::DotProduct,
            CliDistance::Euclidean => Distance::Euclidean,
            CliDistance::Manhattan => Distance::Manhattan,
        }
    }
}

fn distance_as_str(distance: Distance) -> &'static str {
    match distance {
        Distance::CosineSimilarity => "cosine",
        Distance::DotProduct => "dot",
        Distance::Euclidean => "euclidean",
        Distance::Manhattan => "manhattan",
    }
}

#[derive(Debug, Parser)]
#[command(about = "Run custom HNSW insert or search benchmarks with a single configuration")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Insert(InsertCli),
    Search(SearchCli),
}

#[derive(Debug, Parser)]
struct InsertCli {
    #[arg(long, value_delimiter = ',', required = true)]
    sizes: Vec<usize>,
    #[arg(long, default_value_t = 32)]
    dim: usize,
    #[arg(long, value_enum, default_value_t = CliDistance::Cosine)]
    distance: CliDistance,
    #[arg(long = "ef-construction", default_value_t = 64)]
    ef_construction: usize,
    #[arg(long = "def-neighbours", default_value_t = 8)]
    def_neighbours: usize,
    #[arg(long = "max-neighbours", default_value_t = 16)]
    max_neighbours: usize,
    #[arg(long = "max-neighbours-level0", default_value_t = 32)]
    max_neighbours_level0: usize,
    #[arg(long = "level-multiplier", default_value_t = 1.0 / (16_f64).ln())]
    level_multiplier: f64,
    #[arg(long = "extend-candidates", default_value_t = false)]
    extend_candidates: bool,
    #[arg(long = "keep-pruned-connections", default_value_t = false)]
    keep_pruned_connections: bool,
    #[arg(long, default_value_t = 1)]
    segments: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value = "results")]
    output_dir: PathBuf,
    #[arg(long, default_value = "custom")]
    output_name: String,
    #[arg(long = "max-repeats", default_value_t = 3)]
    max_repeats: usize,
    #[arg(long = "max-seconds", default_value_t = 10.0)]
    max_seconds: f64,
}

#[derive(Debug, Parser)]
struct SearchCli {
    #[arg(long, value_delimiter = ',', required = true)]
    sizes: Vec<usize>,
    #[arg(long, default_value_t = 32)]
    dim: usize,
    #[arg(long, value_enum, default_value_t = CliDistance::Cosine)]
    distance: CliDistance,
    #[arg(long = "ef-construction", default_value_t = 64)]
    ef_construction: usize,
    #[arg(long = "def-neighbours", default_value_t = 8)]
    def_neighbours: usize,
    #[arg(long = "max-neighbours", default_value_t = 16)]
    max_neighbours: usize,
    #[arg(long = "max-neighbours-level0", default_value_t = 32)]
    max_neighbours_level0: usize,
    #[arg(long = "level-multiplier", default_value_t = 1.0 / (16_f64).ln())]
    level_multiplier: f64,
    #[arg(long = "extend-candidates", default_value_t = false)]
    extend_candidates: bool,
    #[arg(long = "keep-pruned-connections", default_value_t = false)]
    keep_pruned_connections: bool,
    #[arg(long, default_value_t = 1)]
    segments: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value = "results")]
    output_dir: PathBuf,
    #[arg(long, default_value = "custom")]
    output_name: String,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    baseline: bool,
    #[arg(long, default_value_t = 10_000)]
    queries: usize,
    #[arg(long, default_value_t = 1)]
    k: usize,
    #[arg(long = "ef-search", default_value_t = 16)]
    ef_search: usize,
}

#[derive(Clone, Copy)]
struct BenchmarkParams {
    dim: usize,
    distance: Distance,
    hnsw_params: HnswParams,
    segments: usize,
    seed: u64,
}

struct InsertConfig {
    sizes: Vec<usize>,
    params: BenchmarkParams,
    output_dir: PathBuf,
    output_name: String,
    max_repeats: usize,
    max_seconds: f64,
}

struct SearchConfig {
    sizes: Vec<usize>,
    params: BenchmarkParams,
    output_dir: PathBuf,
    output_name: String,
    baseline: bool,
    queries: usize,
    k: usize,
    ef_search: usize,
}

impl InsertConfig {
    fn from_cli(cli: InsertCli) -> Result<Self, String> {
        let config = Self {
            sizes: cli.sizes,
            params: BenchmarkParams {
                dim: cli.dim,
                distance: cli.distance.into(),
                hnsw_params: HnswParams {
                    ef_construction: cli.ef_construction,
                    def_neighbours: cli.def_neighbours,
                    max_neighbours: cli.max_neighbours,
                    max_neighbours_level0: cli.max_neighbours_level0,
                    level_multiplier: cli.level_multiplier,
                    extend_candidates: cli.extend_candidates,
                    keep_pruned_connections: cli.keep_pruned_connections,
                },
                segments: cli.segments,
                seed: cli.seed,
            },
            output_dir: cli.output_dir,
            output_name: cli.output_name,
            max_repeats: cli.max_repeats,
            max_seconds: cli.max_seconds,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.params.dim == 0 || self.params.segments == 0 || self.max_repeats == 0 {
            return Err(
                "--dim, --segments, and --max-repeats must be greater than zero".to_string(),
            );
        }
        if self.sizes.iter().any(|&size| size == 0) {
            return Err("--sizes entries must be greater than zero".to_string());
        }
        if !self.max_seconds.is_finite() || self.max_seconds <= 0.0 {
            return Err("--max-seconds must be finite and greater than zero".to_string());
        }
        validate_hnsw_params(self.params.hnsw_params)
    }

    fn output_path(&self) -> PathBuf {
        self.output_dir.join(format!(
            "insert_{}_{}.csv",
            self.output_name, self.params.segments
        ))
    }

    fn max_dataset_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

impl SearchConfig {
    fn from_cli(cli: SearchCli) -> Result<Self, String> {
        let config = Self {
            sizes: cli.sizes,
            params: BenchmarkParams {
                dim: cli.dim,
                distance: cli.distance.into(),
                hnsw_params: HnswParams {
                    ef_construction: cli.ef_construction,
                    def_neighbours: cli.def_neighbours,
                    max_neighbours: cli.max_neighbours,
                    max_neighbours_level0: cli.max_neighbours_level0,
                    level_multiplier: cli.level_multiplier,
                    extend_candidates: cli.extend_candidates,
                    keep_pruned_connections: cli.keep_pruned_connections,
                },
                segments: cli.segments,
                seed: cli.seed,
            },
            output_dir: cli.output_dir,
            output_name: cli.output_name,
            baseline: cli.baseline,
            queries: cli.queries,
            k: cli.k,
            ef_search: cli.ef_search,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.params.dim == 0 || self.params.segments == 0 || self.queries == 0 || self.k == 0 {
            return Err(
                "--dim, --segments, --queries, and --k must be greater than zero".to_string(),
            );
        }
        if self.ef_search == 0 {
            return Err("--ef-search must be greater than zero".to_string());
        }
        if self.ef_search < self.k {
            return Err("--ef-search must be greater than or equal to --k".to_string());
        }
        if self.sizes.iter().any(|&size| size == 0) {
            return Err("--sizes entries must be greater than zero".to_string());
        }
        validate_hnsw_params(self.params.hnsw_params)
    }

    fn output_path(&self) -> PathBuf {
        self.output_dir.join(format!(
            "search_{}_{}.csv",
            self.output_name, self.params.segments
        ))
    }

    fn baseline_output_path(&self) -> PathBuf {
        self.output_dir.join(format!(
            "search_baseline_{}_{}.csv",
            self.output_name, self.params.segments
        ))
    }

    fn max_dataset_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

fn validate_hnsw_params(hnsw_params: HnswParams) -> Result<(), String> {
    if hnsw_params.max_neighbours == 0
        || hnsw_params.def_neighbours == 0
        || hnsw_params.def_neighbours > hnsw_params.max_neighbours
        || hnsw_params.max_neighbours_level0 < hnsw_params.max_neighbours
        || hnsw_params.ef_construction < hnsw_params.def_neighbours
    {
        return Err("invalid HNSW graph parameter combination".to_string());
    }
    Ok(())
}

fn ensure_parent(path: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn ensure_output_dir(path: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path)?;
    Ok(())
}

fn build_index(params: BenchmarkParams, points: &[Vec<f32>]) -> Hnsw<usize> {
    let entries: Vec<HnswEntry<usize>> = points
        .iter()
        .cloned()
        .enumerate()
        .map(|(id, point)| HnswEntry { point, data: id })
        .collect();
    let mut index = Hnsw::<usize>::new_with_seed(
        params.dim,
        params.distance,
        params.hnsw_params,
        params.segments,
        params.seed,
    );
    index.insert_batch(entries);
    index
}

fn run_insert(config: InsertConfig) -> Result<(), Box<dyn Error>> {
    ensure_output_dir(&config.output_dir)?;
    let output_path = config.output_path();
    ensure_parent(&output_path)?;
    let all_points = dataset::normalized_points(
        config.max_dataset_size(),
        config.params.dim,
        config.params.seed,
    );

    let mut output = BufWriter::new(File::create(&output_path)?);
    writeln!(
        output,
        "benchmark,distance,dataset_size,dim,runs,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,elapsed_seconds,total_seconds"
    )?;
    output.flush()?;

    for &size in &config.sizes {
        let points = &all_points[..size];
        let mut total_seconds = 0.0;
        let mut runs = 0;

        while runs < config.max_repeats {
            let entries: Vec<HnswEntry<usize>> = points
                .iter()
                .cloned()
                .enumerate()
                .map(|(id, point)| HnswEntry { point, data: id })
                .collect();
            let mut index = Hnsw::<usize>::new_with_seed(
                config.params.dim,
                config.params.distance,
                config.params.hnsw_params,
                config.params.segments,
                config.params.seed,
            );

            let start = Instant::now();
            index.insert_batch(entries);
            let elapsed_seconds = start.elapsed().as_secs_f64();
            runs += 1;
            total_seconds += elapsed_seconds;

            eprintln!("custom insert: size={size}, run={runs}: {elapsed_seconds:.4}s");

            let average_seconds = total_seconds / runs as f64;
            if total_seconds + average_seconds > config.max_seconds {
                break;
            }
        }

        let average_seconds = total_seconds / runs as f64;
        writeln!(
            output,
            "custom,{},{size},{},{runs},{},{},{},{},{},{},{average_seconds:.9},{total_seconds:.9}",
            distance_as_str(config.params.distance),
            config.params.dim,
            config.params.seed,
            config.params.segments,
            config.params.hnsw_params.max_neighbours,
            config.params.hnsw_params.max_neighbours_level0,
            config.params.hnsw_params.def_neighbours,
            config.params.hnsw_params.ef_construction,
        )?;
        output.flush()?;

        eprintln!(
            "custom insert: size={size}, average={average_seconds:.4}s over {runs} run(s), total={total_seconds:.4}s"
        );
    }

    eprintln!("wrote {}", output_path.display());
    Ok(())
}

fn run_search(config: SearchConfig) -> Result<(), Box<dyn Error>> {
    ensure_output_dir(&config.output_dir)?;
    let output_path = config.output_path();
    ensure_parent(&output_path)?;
    let all_points = dataset::normalized_points(
        config.max_dataset_size(),
        config.params.dim,
        config.params.seed,
    );

    let mut output = BufWriter::new(File::create(&output_path)?);
    writeln!(
        output,
        "benchmark,distance,dataset_size,dim,query_count,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,efsearch,success,recall_percent,qps,elapsed_seconds"
    )?;
    output.flush()?;

    let mut baseline_output = if config.baseline {
        let baseline_path = config.baseline_output_path();
        ensure_parent(&baseline_path)?;
        let mut output = BufWriter::new(File::create(&baseline_path)?);
        writeln!(
            output,
            "distance,dataset_size,dim,query_count,seed,k,success,recall_percent,qps,elapsed_seconds"
        )?;
        output.flush()?;
        Some((baseline_path, output))
    } else {
        None
    };

    for &size in &config.sizes {
        let points = &all_points[..size];
        let query_count = config.queries.min(points.len());

        if let Some((_, baseline)) = baseline_output.as_mut() {
            let measurement =
                greedy_search::measure(points, query_count, config.k, config.params.distance);
            writeln!(
                baseline,
                "{},{size},{},{query_count},{},{},{},{:.6},{:.6},{:.9}",
                distance_as_str(config.params.distance),
                config.params.dim,
                config.params.seed,
                config.k,
                measurement.success,
                measurement.recall_percent,
                measurement.qps,
                measurement.elapsed_seconds,
            )?;
            baseline.flush()?;
        }

        let index = build_index(config.params, points);
        let start = Instant::now();
        let results = index.search_batch(&points[..query_count], config.k, config.ef_search);
        let elapsed_seconds = start.elapsed().as_secs_f64();
        let success = results
            .iter()
            .enumerate()
            .filter(|(expected_id, result)| {
                result
                    .iter()
                    .any(|(_, _, found_id)| *found_id == *expected_id)
            })
            .count();
        let recall_percent = success as f64 * 100.0 / query_count as f64;
        let qps = query_count as f64 / elapsed_seconds;

        writeln!(
            output,
            "custom,{},{size},{},{query_count},{},{},{},{},{},{},{},{},{success},{recall_percent:.6},{qps:.6},{elapsed_seconds:.9}",
            distance_as_str(config.params.distance),
            config.params.dim,
            config.params.seed,
            config.params.segments,
            config.params.hnsw_params.max_neighbours,
            config.params.hnsw_params.max_neighbours_level0,
            config.params.hnsw_params.def_neighbours,
            config.params.hnsw_params.ef_construction,
            config.k,
            config.ef_search,
        )?;
        output.flush()?;

        eprintln!(
            "custom search: size={size}, efsearch={}, recall={recall_percent:.4}%, qps={qps:.2}, time={elapsed_seconds:.4}s",
            config.ef_search,
        );
    }

    eprintln!("wrote {}", output_path.display());
    if let Some((baseline_path, _)) = baseline_output {
        eprintln!("wrote {}", baseline_path.display());
    }
    Ok(())
}

fn main() {
    let result = match Cli::parse().command {
        Command::Insert(cli) => InsertConfig::from_cli(cli)
            .map_err(|error| error.into())
            .and_then(run_insert),
        Command::Search(cli) => SearchConfig::from_cli(cli)
            .map_err(|error| error.into())
            .and_then(run_search),
    };

    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
