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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Sweep {
    #[value(name = "m")]
    M,
    #[value(name = "ef_construction")]
    EfConstruction,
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
#[command(about = "Benchmark HNSW insert over parameter sweeps")]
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
    #[arg(long = "max-repeats", default_value_t = 3)]
    max_repeats: usize,
    #[arg(long = "max-seconds", default_value_t = 10.0)]
    max_seconds: f64,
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
    max_repeats: usize,
    max_seconds: f64,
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
            max_repeats: cli.max_repeats,
            max_seconds: cli.max_seconds,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.segments == 0 || self.max_repeats == 0 {
            return Err(
                "--dim, --segments, and --max-repeats must be greater than zero".to_string(),
            );
        }
        if !self.max_seconds.is_finite() || self.max_seconds <= 0.0 {
            return Err("--max-seconds must be finite and greater than zero".to_string());
        }
        if self.values.iter().any(|&value| value == 0) || self.sizes.iter().any(|&size| size == 0) {
            return Err("--values and --sizes entries must be greater than zero".to_string());
        }
        for &value in &self.values {
            validate_hnsw_params(self.hnsw_params_for(value))?;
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
        }
        hnsw_params
    }

    fn output_path(&self) -> PathBuf {
        self.output_dir.join(format!(
            "insert_{}_{}.csv",
            insert_file_token(self.sweep),
            self.segments
        ))
    }

    fn max_dataset_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

fn insert_file_token(sweep: Sweep) -> &'static str {
    match sweep {
        Sweep::M => "m",
        Sweep::EfConstruction => "efconstruction",
    }
}

fn sweep_as_str(sweep: Sweep) -> &'static str {
    match sweep {
        Sweep::M => "m",
        Sweep::EfConstruction => "efconstruction",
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

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    ensure_output_dir(&config.output_dir)?;
    let output_path = config.output_path();
    ensure_parent(&output_path)?;
    let all_points = dataset::normalized_points(config.max_dataset_size(), config.dim, config.seed);

    let mut output = BufWriter::new(File::create(&output_path)?);
    writeln!(
        output,
        "sweep,sweep_value,distance,dataset_size,dim,runs,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,elapsed_seconds,total_seconds"
    )?;
    output.flush()?;

    for &size in &config.sizes {
        let points = &all_points[..size];
        for &value in &config.values {
            let hnsw_params = config.hnsw_params_for(value);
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
                    config.dim,
                    config.distance,
                    hnsw_params,
                    config.segments,
                    config.seed,
                );

                let start = Instant::now();
                index.insert_batch(entries);
                let elapsed_seconds = start.elapsed().as_secs_f64();
                runs += 1;
                total_seconds += elapsed_seconds;

                eprintln!(
                    "insert {}={value}, size={size}, run={runs}: {elapsed_seconds:.4}s",
                    sweep_as_str(config.sweep)
                );

                let average_seconds = total_seconds / runs as f64;
                if total_seconds + average_seconds > config.max_seconds {
                    break;
                }
            }

            let average_seconds = total_seconds / runs as f64;
            writeln!(
                output,
                "{},{value},{},{size},{},{runs},{},{},{},{},{},{},{average_seconds:.9},{total_seconds:.9}",
                sweep_as_str(config.sweep),
                distance_as_str(config.distance),
                config.dim,
                config.seed,
                config.segments,
                hnsw_params.max_neighbours,
                hnsw_params.max_neighbours_level0,
                hnsw_params.def_neighbours,
                hnsw_params.ef_construction,
            )?;
            output.flush()?;

            eprintln!(
                "insert {}={value}, size={size}: average={average_seconds:.4}s over {runs} run(s), total={total_seconds:.4}s",
                sweep_as_str(config.sweep)
            );
        }
    }

    eprintln!("wrote {}", output_path.display());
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
