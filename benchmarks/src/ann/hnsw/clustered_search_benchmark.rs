use std::{
    error::Error,
    fs,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use clap::{Parser, ValueEnum};
use hnsw::{ClusteredHnsw, Distance, HnswEntry, HnswParams};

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
#[command(about = "Run clustered static HNSW search analysis")]
struct Cli {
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
    #[arg(long, default_value_t = 8)]
    clusters: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value = "results")]
    output_dir: PathBuf,
    #[arg(long, default_value = "clustered")]
    output_name: String,
    #[arg(long, default_value_t = 1)]
    k: usize,
    #[arg(long = "ef-search", default_value_t = 32)]
    ef_search: usize,
}

struct Config {
    sizes: Vec<usize>,
    dim: usize,
    distance: Distance,
    hnsw_params: HnswParams,
    clusters: usize,
    seed: u64,
    output_dir: PathBuf,
    output_name: String,
    k: usize,
    ef_search: usize,
}

impl Config {
    fn from_cli(cli: Cli) -> Result<Self, String> {
        let config = Self {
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
            clusters: cli.clusters,
            seed: cli.seed,
            output_dir: cli.output_dir,
            output_name: cli.output_name,
            k: cli.k,
            ef_search: cli.ef_search,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.k == 0 || self.ef_search == 0 || self.clusters == 0 {
            return Err(
                "--dim, --k, --ef-search, and --clusters must be greater than zero".to_string(),
            );
        }
        if self.ef_search < self.k {
            return Err("--ef-search must be greater than or equal to --k".to_string());
        }
        if self.sizes.iter().any(|&size| size == 0) {
            return Err("--sizes entries must be greater than zero".to_string());
        }
        if self.sizes.iter().any(|&size| size < self.clusters) {
            return Err("--sizes entries must be at least --clusters".to_string());
        }
        validate_hnsw_params(self.hnsw_params)
    }

    fn detail_output_path(&self) -> PathBuf {
        self.output_dir
            .join(format!("clustered_search_{}_details.csv", self.output_name))
    }

    fn summary_output_path(&self) -> PathBuf {
        self.output_dir
            .join(format!("clustered_search_{}_summary.csv", self.output_name))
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

fn build_index(config: &Config, points: &[Vec<f32>]) -> ClusteredHnsw<usize> {
    let entries: Vec<HnswEntry<usize>> = points
        .iter()
        .cloned()
        .enumerate()
        .map(|(id, point)| HnswEntry { point, data: id })
        .collect();

    ClusteredHnsw::build_with_seed(
        config.dim,
        config.distance,
        config.hnsw_params,
        config.clusters,
        config.seed,
        entries,
    )
}

fn serialize_ranked_clusters(ranked_clusters: &[(usize, f32)]) -> String {
    ranked_clusters
        .iter()
        .map(|(cluster_id, distance)| format!("{cluster_id}:{distance:.6}"))
        .collect::<Vec<_>>()
        .join("|")
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    let detail_output_path = config.detail_output_path();
    let summary_output_path = config.summary_output_path();
    ensure_parent(&detail_output_path)?;
    ensure_parent(&summary_output_path)?;

    let all_points = dataset::normalized_points(config.max_dataset_size(), config.dim, config.seed);

    let mut detail_output = BufWriter::new(File::create(&detail_output_path)?);
    writeln!(
        detail_output,
        "distance,dataset_size,dim,query_count,seed,clusters,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef_search,query_id,winner_id,winner_distance,winner_cluster_id,winner_cluster_rank,ranked_clusters"
    )?;

    let mut summary_output = BufWriter::new(File::create(&summary_output_path)?);
    writeln!(
        summary_output,
        "distance,dataset_size,dim,query_count,seed,clusters,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef_search,cluster_rank,winner_count,winner_percent"
    )?;

    for &size in &config.sizes {
        let points = &all_points[..size];
        let index = build_index(&config, points);
        let query_count = points.len();
        let mut rank_counts = vec![0usize; config.clusters];

        for (query_id, query) in points.iter().enumerate() {
            let stats = index.search_with_stats(query, config.k, config.ef_search);
            let winner = stats
                .results
                .first()
                .expect("clustered search must return a result");
            let winner_cluster_rank = stats
                .winner_cluster_rank
                .expect("winner cluster rank must exist");

            rank_counts[winner_cluster_rank - 1] += 1;

            writeln!(
                detail_output,
                "{},{size},{},{query_count},{},{},{},{},{},{},{},{},{query_id},{},{:.6},{},{},{}",
                distance_as_str(config.distance),
                config.dim,
                config.seed,
                config.clusters,
                config.hnsw_params.max_neighbours,
                config.hnsw_params.max_neighbours_level0,
                config.hnsw_params.def_neighbours,
                config.hnsw_params.ef_construction,
                config.k,
                config.ef_search,
                winner.global_id,
                winner.distance,
                winner.cluster_id,
                winner_cluster_rank,
                serialize_ranked_clusters(&stats.ranked_clusters),
            )?;
        }
        detail_output.flush()?;

        for (cluster_rank, winner_count) in rank_counts.into_iter().enumerate() {
            let winner_percent = winner_count as f64 * 100.0 / query_count as f64;
            writeln!(
                summary_output,
                "{},{size},{},{query_count},{},{},{},{},{},{},{},{},{},{winner_count},{winner_percent:.6}",
                distance_as_str(config.distance),
                config.dim,
                config.seed,
                config.clusters,
                config.hnsw_params.max_neighbours,
                config.hnsw_params.max_neighbours_level0,
                config.hnsw_params.def_neighbours,
                config.hnsw_params.ef_construction,
                config.k,
                config.ef_search,
                cluster_rank + 1,
            )?;
        }
        summary_output.flush()?;

        eprintln!(
            "clustered search: size={size}, queries={query_count}, clusters={}, detail={}, summary={}",
            config.clusters,
            detail_output_path.display(),
            summary_output_path.display(),
        );
    }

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
