use std::{
    error::Error,
    fs,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, ValueEnum};
use hnsw::{Distance, Hnsw, HnswEntry, HnswParams};

#[path = "../dataset.rs"]
mod dataset;

#[path = "../greedy_search.rs"]
mod greedy_search;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Sweep {
    #[value(name = "m")]
    M,
    #[value(name = "ef_construction")]
    EfConstruction,
    #[value(name = "ef_search")]
    EfSearch,
}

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
#[command(about = "Benchmark HNSW search over parameter sweeps")]
struct Cli {
    #[arg(long, value_enum, required = true)]
    sweep: Sweep,
    #[arg(long, value_delimiter = ',', required = true)]
    values: Vec<usize>,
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
    #[arg(long, default_value_t = true)]
    baseline: bool,
    #[arg(long, default_value_t = 10_000)]
    queries: usize,
    #[arg(long, default_value_t = 1)]
    k: usize,
    #[arg(long = "ef-search", default_value_t = 16)]
    ef_search: usize,
}

struct Config {
    sweep: Sweep,
    values: Vec<usize>,
    sizes: Vec<usize>,
    dim: usize,
    distance: Distance,
    hnsw_params: HnswParams,
    segments: usize,
    seed: u64,
    output_dir: PathBuf,
    baseline: bool,
    queries: usize,
    k: usize,
    ef_search: usize,
}

impl Config {
    fn from_cli(cli: Cli) -> Result<Self, String> {
        let config = Self {
            sweep: cli.sweep,
            values: cli.values,
            sizes: cli.sizes,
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
            output_dir: cli.output_dir,
            baseline: cli.baseline,
            queries: cli.queries,
            k: cli.k,
            ef_search: cli.ef_search,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.segments == 0 || self.queries == 0 || self.k == 0 {
            return Err(
                "--dim, --segments, --queries, and --k must be greater than zero".to_string(),
            );
        }
        if self.ef_search == 0 {
            return Err("--ef-search must be greater than zero".to_string());
        }
        if self.values.iter().any(|&value| value == 0) || self.sizes.iter().any(|&size| size == 0) {
            return Err("--values and --sizes entries must be greater than zero".to_string());
        }
        for &value in &self.values {
            let hnsw_params = self.hnsw_params_for(value);
            let ef_search = self.ef_search_for(value);
            if ef_search < self.k {
                return Err(format!(
                    "{}={value} uses ef_search ({}) smaller than k ({})",
                    sweep_as_str(self.sweep),
                    ef_search,
                    self.k
                ));
            }
            validate_hnsw_params(hnsw_params)?;
        }
        Ok(())
    }

    fn hnsw_params_for(&self, value: usize) -> HnswParams {
        let mut hnsw_params = self.hnsw_params;
        match self.sweep {
            Sweep::M => {
                hnsw_params.def_neighbours = value;
                hnsw_params.max_neighbours = value * 2;
                hnsw_params.max_neighbours_level0 = hnsw_params.max_neighbours * 2;
            }
            Sweep::EfConstruction => hnsw_params.ef_construction = value,
            Sweep::EfSearch => {}
        }
        hnsw_params
    }

    fn ef_search_for(&self, value: usize) -> usize {
        match self.sweep {
            Sweep::EfSearch => value,
            Sweep::M | Sweep::EfConstruction => self.ef_search,
        }
    }

    fn output_path(&self) -> PathBuf {
        self.output_dir.join(format!(
            "search_{}_{}.csv",
            search_file_token(self.sweep),
            self.segments
        ))
    }

    fn baseline_output_path(&self) -> PathBuf {
        self.output_dir
            .join(format!("search_baseline_{}.csv", self.segments))
    }

    fn max_dataset_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

fn search_file_token(sweep: Sweep) -> &'static str {
    match sweep {
        Sweep::M => "m",
        Sweep::EfConstruction => "efconstruction",
        Sweep::EfSearch => "efsearch",
    }
}

fn sweep_as_str(sweep: Sweep) -> &'static str {
    match sweep {
        Sweep::M => "m",
        Sweep::EfConstruction => "efconstruction",
        Sweep::EfSearch => "efsearch",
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

fn ensure_output_dir(path: &PathBuf) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(path)?;
    Ok(())
}

fn build_index(config: &Config, points: &[Vec<f32>], hnsw_params: HnswParams) -> Hnsw<usize> {
    let entries: Vec<HnswEntry<usize>> = points
        .iter()
        .cloned()
        .enumerate()
        .map(|(id, point)| HnswEntry { point, data: id })
        .collect();
    let mut index = Hnsw::<usize>::new_with_seed(
        config.dim,
        config.distance,
        hnsw_params,
        config.segments,
        config.seed,
    );
    index.insert_batch(entries);
    index
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    ensure_output_dir(&config.output_dir)?;
    let output_path = config.output_path();
    ensure_parent(&output_path)?;
    let all_points = dataset::normalized_points(config.max_dataset_size(), config.dim, config.seed);

    let mut output = BufWriter::new(File::create(&output_path)?);
    writeln!(
        output,
        "sweep,sweep_value,distance,dataset_size,dim,query_count,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef,success,recall_percent,qps,elapsed_seconds"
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
        if let Some((_, output)) = baseline_output.as_mut() {
            let measurement =
                greedy_search::measure(&points, query_count, config.k, config.distance);
            writeln!(
                output,
                "{},{size},{},{query_count},{},{},{},{:.6},{:.6},{:.9}",
                distance_as_str(config.distance),
                config.dim,
                config.seed,
                config.k,
                measurement.success,
                measurement.recall_percent,
                measurement.qps,
                measurement.elapsed_seconds,
            )?;
            output.flush()?;
            eprintln!(
                "search baseline: size={size}, recall={:.4}%, qps={:.2}, time={:.4}s",
                measurement.recall_percent, measurement.qps, measurement.elapsed_seconds
            );
        }

        match config.sweep {
            Sweep::EfSearch => {
                let index = build_index(&config, &points, config.hnsw_params);
                for &value in &config.values {
                    let hnsw_params = config.hnsw_params_for(value);
                    measure_and_write(
                        &mut output,
                        &config,
                        &points,
                        size,
                        query_count,
                        value,
                        hnsw_params,
                        config.ef_search_for(value),
                        &index,
                    )?;
                }
            }
            Sweep::M | Sweep::EfConstruction => {
                for &value in &config.values {
                    let hnsw_params = config.hnsw_params_for(value);
                    let index = build_index(&config, &points, hnsw_params);
                    measure_and_write(
                        &mut output,
                        &config,
                        &points,
                        size,
                        query_count,
                        value,
                        hnsw_params,
                        config.ef_search_for(value),
                        &index,
                    )?;
                }
            }
        }
    }

    eprintln!("wrote {}", output_path.display());
    if let Some((baseline_path, _)) = baseline_output {
        eprintln!("wrote {}", baseline_path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure_and_write(
    output: &mut BufWriter<File>,
    config: &Config,
    points: &[Vec<f32>],
    size: usize,
    query_count: usize,
    value: usize,
    hnsw_params: HnswParams,
    ef_search: usize,
    index: &Hnsw<usize>,
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let results = index.search_batch(&points[..query_count], config.k, ef_search);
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
        "{},{value},{},{size},{},{query_count},{},{},{},{},{},{},{},{},{success},{recall_percent:.6},{qps:.6},{elapsed_seconds:.9}",
        sweep_as_str(config.sweep),
        distance_as_str(config.distance),
        config.dim,
        config.seed,
        config.segments,
        hnsw_params.max_neighbours,
        hnsw_params.max_neighbours_level0,
        hnsw_params.def_neighbours,
        hnsw_params.ef_construction,
        config.k,
        ef_search,
    )?;
    output.flush()?;
    eprintln!(
        "search {}={value}, size={size}, ef={}, recall={recall_percent:.4}%, qps={qps:.2}, time={elapsed_seconds:.4}s",
        sweep_as_str(config.sweep),
        ef_search,
    );
    Ok(())
}

fn main() {
    let result = Config::from_cli(Cli::parse())
        .map_err(|error| error.into())
        .and_then(run);

    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
