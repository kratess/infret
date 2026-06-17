use std::{
    error::Error,
    fs,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use clap::{Parser, ValueEnum};
use hnsw::{ClusteredHnsw, Distance, Hnsw, HnswEntry, HnswParams};

#[path = "../dataset.rs"]
mod dataset;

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
#[command(about = "Compare all-partition HNSW with first-cluster static clustered HNSW")]
struct Cli {
    #[arg(long = "size", default_value_t = 100_000)]
    size: usize,
    #[arg(long, default_value_t = 1024)]
    dim: usize,
    #[arg(long, value_enum, default_value_t = CliDistance::Cosine)]
    distance: CliDistance,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 8)]
    segments: usize,
    #[arg(long, default_value_t = 8)]
    clusters: usize,
    #[arg(long, default_value_t = 1)]
    k: usize,
    #[arg(long, default_value_t = 80.0)]
    min_recall: f64,
    #[arg(long, default_value = "research/hnsw/static-clustered-batch")]
    output_dir: PathBuf,
}

#[derive(Clone, Copy)]
struct Attempt {
    def_neighbours: usize,
    ef_construction: usize,
    ef_search: usize,
}

impl Attempt {
    fn params(self) -> HnswParams {
        HnswParams {
            ef_construction: self.ef_construction,
            def_neighbours: self.def_neighbours,
            max_neighbours: self.def_neighbours * 2,
            max_neighbours_level0: self.def_neighbours * 4,
            level_multiplier: 1.0 / (16_f64).ln(),
            extend_candidates: false,
            keep_pruned_connections: false,
        }
    }
}

struct Config {
    size: usize,
    dim: usize,
    distance: Distance,
    seed: u64,
    segments: usize,
    clusters: usize,
    k: usize,
    min_recall: f64,
    output_dir: PathBuf,
}

impl Config {
    fn from_cli(cli: Cli) -> Result<Self, String> {
        let config = Self {
            size: cli.size,
            dim: cli.dim,
            distance: cli.distance.into(),
            seed: cli.seed,
            segments: cli.segments,
            clusters: cli.clusters,
            k: cli.k,
            min_recall: cli.min_recall,
            output_dir: cli.output_dir,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.size == 0
            || self.dim == 0
            || self.segments == 0
            || self.clusters == 0
            || self.k == 0
        {
            return Err(
                "--size, --dim, --segments, --clusters, and --k must be greater than zero"
                    .to_string(),
            );
        }
        if self.size < self.clusters {
            return Err("--size must be at least --clusters".to_string());
        }
        if !(0.0..=100.0).contains(&self.min_recall) {
            return Err("--min-recall must be between 0 and 100".to_string());
        }
        Ok(())
    }

    fn comparison_path(&self) -> PathBuf {
        self.output_dir.join("comparison.csv")
    }

    fn rank_summary_path(&self) -> PathBuf {
        self.output_dir.join("cluster_rank_summary.csv")
    }
}

struct Measurement {
    success: usize,
    recall_percent: f64,
    qps: f64,
    elapsed_seconds: f64,
}

fn ensure_parent(path: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn entries(points: &[Vec<f32>]) -> Vec<HnswEntry<usize>> {
    points
        .iter()
        .cloned()
        .enumerate()
        .map(|(id, point)| HnswEntry { point, data: id })
        .collect()
}

fn measure_normal(
    index: &Hnsw<usize>,
    points: &[Vec<f32>],
    k: usize,
    ef_search: usize,
) -> Measurement {
    let start = Instant::now();
    let results = index.search_batch(points, k, ef_search);
    let elapsed_seconds = start.elapsed().as_secs_f64();
    measure_results(results, points.len(), elapsed_seconds)
}

fn measure_clustered_first(
    index: &ClusteredHnsw<usize>,
    points: &[Vec<f32>],
    k: usize,
    ef_search: usize,
) -> Measurement {
    let start = Instant::now();
    let results = index.search_top_clusters_batch(points, k, ef_search, 1);
    let elapsed_seconds = start.elapsed().as_secs_f64();
    let success = results
        .iter()
        .enumerate()
        .filter(|(expected_id, result)| {
            result
                .iter()
                .any(|found| found.global_id == *expected_id || found.data == *expected_id)
        })
        .count();
    let recall_percent = success as f64 * 100.0 / points.len() as f64;
    let qps = points.len() as f64 / elapsed_seconds;

    Measurement {
        success,
        recall_percent,
        qps,
        elapsed_seconds,
    }
}

fn measure_results(
    results: Vec<Vec<(usize, f32, usize)>>,
    query_count: usize,
    elapsed_seconds: f64,
) -> Measurement {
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

    Measurement {
        success,
        recall_percent,
        qps,
        elapsed_seconds,
    }
}

fn write_comparison_header(output: &mut BufWriter<File>) -> Result<(), Box<dyn Error>> {
    writeln!(
        output,
        "selected,attempt,method,distance,dataset_size,dim,query_count,seed,segments,clusters,searched_partitions,searched_clusters,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef_search,success,recall_percent,qps,elapsed_seconds"
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_measurement(
    output: &mut BufWriter<File>,
    selected: bool,
    attempt_idx: usize,
    method: &str,
    config: &Config,
    attempt: Attempt,
    searched_partitions: usize,
    searched_clusters: usize,
    measurement: &Measurement,
) -> Result<(), Box<dyn Error>> {
    let params = attempt.params();
    writeln!(
        output,
        "{selected},{attempt_idx},{method},{},{},{},{},{},{},{},{searched_partitions},{searched_clusters},{},{},{},{},{},{},{},{:.6},{:.6},{:.9}",
        distance_as_str(config.distance),
        config.size,
        config.dim,
        config.size,
        config.seed,
        config.segments,
        config.clusters,
        params.max_neighbours,
        params.max_neighbours_level0,
        params.def_neighbours,
        params.ef_construction,
        config.k,
        attempt.ef_search,
        measurement.success,
        measurement.recall_percent,
        measurement.qps,
        measurement.elapsed_seconds,
    )?;
    Ok(())
}

fn write_rank_summary(
    config: &Config,
    attempt: Attempt,
    index: &ClusteredHnsw<usize>,
    points: &[Vec<f32>],
) -> Result<(), Box<dyn Error>> {
    let path = config.rank_summary_path();
    ensure_parent(&path)?;
    let mut output = BufWriter::new(File::create(&path)?);
    let params = attempt.params();
    writeln!(
        output,
        "distance,dataset_size,dim,query_count,seed,clusters,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef_search,cluster_rank,winner_count,winner_percent"
    )?;

    let mut rank_counts = vec![0usize; config.clusters];
    for stats in index.search_top_clusters_batch_with_stats(
        points,
        config.k,
        attempt.ef_search,
        config.clusters,
    ) {
        let rank = stats
            .winner_cluster_rank
            .expect("clustered search must produce a winner rank");
        rank_counts[rank - 1] += 1;
    }

    for (rank_idx, count) in rank_counts.into_iter().enumerate() {
        let winner_percent = count as f64 * 100.0 / points.len() as f64;
        writeln!(
            output,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{winner_percent:.6}",
            distance_as_str(config.distance),
            config.size,
            config.dim,
            points.len(),
            config.seed,
            config.clusters,
            params.max_neighbours,
            params.max_neighbours_level0,
            params.def_neighbours,
            params.ef_construction,
            config.k,
            attempt.ef_search,
            rank_idx + 1,
            count,
        )?;
    }
    output.flush()?;
    Ok(())
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(&config.output_dir)?;
    let comparison_path = config.comparison_path();
    ensure_parent(&comparison_path)?;

    let points = dataset::normalized_points(config.size, config.dim, config.seed);
    let attempts = [
        Attempt {
            def_neighbours: 16,
            ef_construction: 64,
            ef_search: 32,
        },
        Attempt {
            def_neighbours: 16,
            ef_construction: 128,
            ef_search: 64,
        },
        Attempt {
            def_neighbours: 24,
            ef_construction: 128,
            ef_search: 64,
        },
    ];

    let mut output = BufWriter::new(File::create(&comparison_path)?);
    write_comparison_header(&mut output)?;

    let mut selected_attempt = None;
    let mut selected_clustered_index = None;

    for (attempt_idx, attempt) in attempts.iter().copied().enumerate() {
        let params = attempt.params();
        eprintln!(
            "attempt {}: m={}, ef_construction={}, ef_search={}",
            attempt_idx + 1,
            attempt.def_neighbours,
            attempt.ef_construction,
            attempt.ef_search
        );

        let mut normal = Hnsw::new_with_seed(
            config.dim,
            config.distance,
            params,
            config.segments,
            config.seed,
        );
        normal.insert_batch(entries(&points));
        let normal_measurement = measure_normal(&normal, &points, config.k, attempt.ef_search);

        let clustered = ClusteredHnsw::build_with_seed(
            config.dim,
            config.distance,
            params,
            config.clusters,
            config.seed,
            entries(&points),
        );
        let clustered_measurement =
            measure_clustered_first(&clustered, &points, config.k, attempt.ef_search);
        let selected =
            clustered_measurement.recall_percent >= config.min_recall && selected_attempt.is_none();

        write_measurement(
            &mut output,
            selected,
            attempt_idx + 1,
            "normal_all_partitions",
            &config,
            attempt,
            config.segments,
            0,
            &normal_measurement,
        )?;
        write_measurement(
            &mut output,
            selected,
            attempt_idx + 1,
            "clustered_first_cluster",
            &config,
            attempt,
            0,
            1,
            &clustered_measurement,
        )?;
        output.flush()?;

        eprintln!(
            "normal recall={:.4}% qps={:.2}; clustered first recall={:.4}% qps={:.2}",
            normal_measurement.recall_percent,
            normal_measurement.qps,
            clustered_measurement.recall_percent,
            clustered_measurement.qps,
        );

        if selected {
            selected_attempt = Some(attempt);
            selected_clustered_index = Some(clustered);
            break;
        }
    }

    let selected_attempt =
        selected_attempt.ok_or("no clustered attempt reached the minimum recall threshold")?;
    let selected_clustered_index = selected_clustered_index.expect("selected index must exist");
    write_rank_summary(
        &config,
        selected_attempt,
        &selected_clustered_index,
        &points,
    )?;

    eprintln!("wrote {}", comparison_path.display());
    eprintln!("wrote {}", config.rank_summary_path().display());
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
