use std::{
    error::Error,
    fs,
    fs::File,
    hint::black_box,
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

#[derive(Clone, Copy)]
enum Sweep {
    M,
    EfConstruction,
    EfSearch,
}

fn sweep_as_str(sweep: Sweep) -> &'static str {
    match sweep {
        Sweep::M => "m",
        Sweep::EfConstruction => "efconstruction",
        Sweep::EfSearch => "efsearch",
    }
}

#[derive(Debug, Parser)]
#[command(about = "Run standard HNSW insert and search benchmarks in one pass")]
struct Cli {
    #[arg(long, value_delimiter = ',', required = true)]
    sizes: Vec<usize>,
    #[arg(long, default_value_t = 32)]
    dim: usize,
    #[arg(long, value_enum, default_value_t = CliDistance::Cosine)]
    distance: CliDistance,
    #[arg(
        long = "insert-efconstruction-values",
        value_delimiter = ',',
        required = true
    )]
    insert_efconstruction_values: Vec<usize>,
    #[arg(long = "insert-m-values", value_delimiter = ',', required = true)]
    insert_m_values: Vec<usize>,
    #[arg(
        long = "search-efconstruction-values",
        value_delimiter = ',',
        required = true
    )]
    search_efconstruction_values: Vec<usize>,
    #[arg(
        long = "search-efsearch-values",
        value_delimiter = ',',
        required = true
    )]
    search_efsearch_values: Vec<usize>,
    #[arg(long = "search-m-values", value_delimiter = ',', required = true)]
    search_m_values: Vec<usize>,
    #[arg(long = "ef-construction", default_value_t = 64)]
    ef_construction: usize,
    #[arg(long = "def-neighbours", default_value_t = 8)]
    insert_def_neighbours: usize,
    #[arg(long = "max-neighbours", default_value_t = 16)]
    insert_max_neighbours: usize,
    #[arg(long = "max-neighbours-level0", default_value_t = 32)]
    insert_max_neighbours_level0: usize,
    #[arg(long = "level-multiplier", default_value_t = 1.0 / (16_f64).ln())]
    insert_level_multiplier: f64,
    #[arg(long = "extend-candidates", default_value_t = false)]
    insert_extend_candidates: bool,
    #[arg(long = "keep-pruned-connections", default_value_t = false)]
    insert_keep_pruned_connections: bool,
    #[arg(long = "search-def-neighbours", default_value_t = 8)]
    search_def_neighbours: usize,
    #[arg(long = "search-max-neighbours", default_value_t = 16)]
    search_max_neighbours: usize,
    #[arg(long = "search-max-neighbours-level0", default_value_t = 32)]
    search_max_neighbours_level0: usize,
    #[arg(long = "search-level-multiplier", default_value_t = 1.0 / (16_f64).ln())]
    search_level_multiplier: f64,
    #[arg(long = "search-extend-candidates", default_value_t = false)]
    search_extend_candidates: bool,
    #[arg(long = "search-keep-pruned-connections", default_value_t = false)]
    search_keep_pruned_connections: bool,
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
    #[arg(long = "insert-baseline", default_value_t = true, action = clap::ArgAction::Set)]
    insert_baseline: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    search_baseline: bool,
    #[arg(long, default_value_t = 10_000)]
    queries: usize,
    #[arg(long, default_value_t = 1)]
    k: usize,
    #[arg(long = "ef-search", default_value_t = 16)]
    ef_search: usize,
}

struct Config {
    sizes: Vec<usize>,
    dim: usize,
    distance: Distance,
    insert_base_params: HnswParams,
    search_base_params: HnswParams,
    segments: usize,
    seed: u64,
    output_dir: PathBuf,
    max_repeats: usize,
    max_seconds: f64,
    insert_baseline: bool,
    search_baseline: bool,
    queries: usize,
    k: usize,
    ef_search: usize,
    insert_efconstruction_values: Vec<usize>,
    insert_m_values: Vec<usize>,
    search_efconstruction_values: Vec<usize>,
    search_efsearch_values: Vec<usize>,
    search_m_values: Vec<usize>,
}

impl Config {
    fn from_cli(cli: Cli) -> Result<Self, String> {
        let config = Self {
            sizes: cli.sizes,
            dim: cli.dim,
            distance: cli.distance.into(),
            insert_base_params: HnswParams {
                ef_construction: cli.ef_construction,
                def_neighbours: cli.insert_def_neighbours,
                max_neighbours: cli.insert_max_neighbours,
                max_neighbours_level0: cli.insert_max_neighbours_level0,
                level_multiplier: cli.insert_level_multiplier,
                extend_candidates: cli.insert_extend_candidates,
                keep_pruned_connections: cli.insert_keep_pruned_connections,
            },
            search_base_params: HnswParams {
                ef_construction: cli.ef_construction,
                def_neighbours: cli.search_def_neighbours,
                max_neighbours: cli.search_max_neighbours,
                max_neighbours_level0: cli.search_max_neighbours_level0,
                level_multiplier: cli.search_level_multiplier,
                extend_candidates: cli.search_extend_candidates,
                keep_pruned_connections: cli.search_keep_pruned_connections,
            },
            segments: cli.segments,
            seed: cli.seed,
            output_dir: cli.output_dir,
            max_repeats: cli.max_repeats,
            max_seconds: cli.max_seconds,
            insert_baseline: cli.insert_baseline,
            search_baseline: cli.search_baseline,
            queries: cli.queries,
            k: cli.k,
            ef_search: cli.ef_search,
            insert_efconstruction_values: cli.insert_efconstruction_values,
            insert_m_values: cli.insert_m_values,
            search_efconstruction_values: cli.search_efconstruction_values,
            search_efsearch_values: cli.search_efsearch_values,
            search_m_values: cli.search_m_values,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.segments == 0 || self.max_repeats == 0 {
            return Err("--dim, --segments, and --max-repeats must be greater than zero".into());
        }
        if self.queries == 0 || self.k == 0 {
            return Err("--queries and --k must be greater than zero".into());
        }
        if self.ef_search == 0 {
            return Err("--ef-search must be greater than zero".into());
        }
        if self.ef_search < self.k {
            return Err("--ef-search must be greater than or equal to --k".into());
        }
        if !self.max_seconds.is_finite() || self.max_seconds <= 0.0 {
            return Err("--max-seconds must be finite and greater than zero".into());
        }
        if self.sizes.iter().any(|&size| size == 0) {
            return Err("--sizes entries must be greater than zero".into());
        }
        for values in [
            &self.insert_efconstruction_values,
            &self.insert_m_values,
            &self.search_efconstruction_values,
            &self.search_efsearch_values,
            &self.search_m_values,
        ] {
            if values.is_empty() || values.iter().any(|&value| value == 0) {
                return Err("benchmark values must be non-empty and greater than zero".into());
            }
        }
        for &value in &self.insert_efconstruction_values {
            validate_hnsw_params(self.insert_hnsw_params_for(Sweep::EfConstruction, value))?;
        }
        for &value in &self.insert_m_values {
            validate_hnsw_params(self.insert_hnsw_params_for(Sweep::M, value))?;
        }
        for &value in &self.search_efconstruction_values {
            validate_hnsw_params(self.search_hnsw_params_for(Sweep::EfConstruction, value))?;
        }
        for &value in &self.search_m_values {
            validate_hnsw_params(self.search_hnsw_params_for(Sweep::M, value))?;
        }
        Ok(())
    }

    fn max_dataset_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }

    fn hnsw_params_for(base_params: HnswParams, sweep: Sweep, value: usize) -> HnswParams {
        let mut params = base_params;
        match sweep {
            Sweep::M => {
                params.def_neighbours = value;
                params.max_neighbours = value * 2;
                params.max_neighbours_level0 = params.max_neighbours * 2;
            }
            Sweep::EfConstruction => params.ef_construction = value,
            Sweep::EfSearch => {}
        }
        params
    }

    fn insert_hnsw_params_for(&self, sweep: Sweep, value: usize) -> HnswParams {
        Self::hnsw_params_for(self.insert_base_params, sweep, value)
    }

    fn search_hnsw_params_for(&self, sweep: Sweep, value: usize) -> HnswParams {
        Self::hnsw_params_for(self.search_base_params, sweep, value)
    }

    fn insert_output_path(&self, sweep: Sweep) -> PathBuf {
        self.output_dir.join(format!(
            "insert_{}_{}.csv",
            sweep_as_str(sweep),
            self.segments
        ))
    }

    fn search_output_path(&self, sweep: Sweep) -> PathBuf {
        self.output_dir.join(format!(
            "search_{}_{}.csv",
            sweep_as_str(sweep),
            self.segments
        ))
    }

    fn baseline_output_path(&self) -> PathBuf {
        self.output_dir
            .join(format!("search_baseline_{}.csv", self.segments))
    }

    fn insert_baseline_output_path(&self) -> PathBuf {
        self.output_dir
            .join(format!("insert_baseline_{}.csv", self.segments))
    }
}

fn validate_hnsw_params(hnsw_params: HnswParams) -> Result<(), String> {
    if hnsw_params.max_neighbours == 0
        || hnsw_params.def_neighbours == 0
        || hnsw_params.def_neighbours > hnsw_params.max_neighbours
        || hnsw_params.max_neighbours_level0 < hnsw_params.max_neighbours
        || hnsw_params.ef_construction < hnsw_params.def_neighbours
    {
        return Err("invalid HNSW graph parameter combination".into());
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

fn open_writer(path: &Path) -> Result<BufWriter<File>, Box<dyn Error>> {
    ensure_parent(path)?;
    Ok(BufWriter::new(File::create(path)?))
}

fn measure_insert_baseline(
    points: &[Vec<f32>],
    max_repeats: usize,
    max_seconds: f64,
) -> (usize, f64, f64) {
    let mut total_seconds = 0.0;
    let mut runs = 0;

    while runs < max_repeats {
        let start = Instant::now();
        let stored_points: Vec<Vec<f32>> = points.to_vec();
        let stored_ids: Vec<usize> = (0..points.len()).collect();
        black_box((&stored_points, &stored_ids));
        let elapsed_seconds = start.elapsed().as_secs_f64();
        runs += 1;
        total_seconds += elapsed_seconds;

        let average_seconds = total_seconds / runs as f64;
        if total_seconds + average_seconds > max_seconds {
            break;
        }
    }

    let average_seconds = total_seconds / runs as f64;
    (runs, average_seconds, total_seconds)
}

fn run(config: Config) -> Result<(), Box<dyn Error>> {
    ensure_output_dir(&config.output_dir)?;

    let all_points = dataset::normalized_points(config.max_dataset_size(), config.dim, config.seed);

    let mut insert_efconstruction = open_writer(&config.insert_output_path(Sweep::EfConstruction))?;
    let mut insert_m = open_writer(&config.insert_output_path(Sweep::M))?;
    let mut search_efconstruction = open_writer(&config.search_output_path(Sweep::EfConstruction))?;
    let mut search_efsearch = open_writer(&config.search_output_path(Sweep::EfSearch))?;
    let mut search_m = open_writer(&config.search_output_path(Sweep::M))?;

    writeln!(
        insert_efconstruction,
        "sweep,sweep_value,distance,dataset_size,dim,runs,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,elapsed_seconds,total_seconds"
    )?;
    writeln!(
        insert_m,
        "sweep,sweep_value,distance,dataset_size,dim,runs,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,elapsed_seconds,total_seconds"
    )?;
    writeln!(
        search_efconstruction,
        "sweep,sweep_value,distance,dataset_size,dim,query_count,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef,success,recall_percent,qps,elapsed_seconds"
    )?;
    writeln!(
        search_efsearch,
        "sweep,sweep_value,distance,dataset_size,dim,query_count,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef,success,recall_percent,qps,elapsed_seconds"
    )?;
    writeln!(
        search_m,
        "sweep,sweep_value,distance,dataset_size,dim,query_count,seed,segments,max_neighbours,max_neighbours_level0,def_neighbours,ef_construction,k,ef,success,recall_percent,qps,elapsed_seconds"
    )?;

    let mut insert_baseline_output = if config.insert_baseline {
        let baseline_path = config.insert_baseline_output_path();
        let mut output = open_writer(&baseline_path)?;
        writeln!(
            output,
            "distance,dataset_size,dim,runs,seed,segments,elapsed_seconds,total_seconds"
        )?;
        Some((baseline_path, output))
    } else {
        None
    };

    let mut baseline_output = if config.search_baseline {
        let baseline_path = config.baseline_output_path();
        let mut output = open_writer(&baseline_path)?;
        writeln!(
            output,
            "distance,dataset_size,dim,query_count,seed,k,success,recall_percent,qps,elapsed_seconds"
        )?;
        Some((baseline_path, output))
    } else {
        None
    };

    for &size in &config.sizes {
        let points = &all_points[..size];
        let query_count = config.queries.min(points.len());

        if let Some((_, output)) = insert_baseline_output.as_mut() {
            let (runs, average_seconds, total_seconds) =
                measure_insert_baseline(points, config.max_repeats, config.max_seconds);
            writeln!(
                output,
                "{},{size},{},{runs},{},{},{average_seconds:.9},{total_seconds:.9}",
                distance_as_str(config.distance),
                config.dim,
                config.seed,
                config.segments,
            )?;
            output.flush()?;
        }

        if let Some((_, output)) = baseline_output.as_mut() {
            let measurement =
                greedy_search::measure(points, query_count, config.k, config.distance);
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
        }

        run_insert_sweep(
            &config,
            points,
            size,
            Sweep::EfConstruction,
            &config.insert_efconstruction_values,
            &mut insert_efconstruction,
        )?;
        run_insert_sweep(
            &config,
            points,
            size,
            Sweep::M,
            &config.insert_m_values,
            &mut insert_m,
        )?;
        run_search_efconstruction(
            &config,
            points,
            size,
            query_count,
            &mut search_efconstruction,
        )?;
        run_search_efsearch(&config, points, size, query_count, &mut search_efsearch)?;
        run_search_m(&config, points, size, query_count, &mut search_m)?;
    }

    for mut writer in [
        insert_efconstruction,
        insert_m,
        search_efconstruction,
        search_efsearch,
        search_m,
    ] {
        writer.flush()?;
    }

    if let Some((baseline_path, mut output)) = insert_baseline_output {
        output.flush()?;
        eprintln!("wrote {}", baseline_path.display());
    }
    if let Some((baseline_path, mut output)) = baseline_output {
        output.flush()?;
        eprintln!("wrote {}", baseline_path.display());
    }
    for path in [
        config.insert_output_path(Sweep::EfConstruction),
        config.insert_output_path(Sweep::M),
        config.search_output_path(Sweep::EfConstruction),
        config.search_output_path(Sweep::EfSearch),
        config.search_output_path(Sweep::M),
    ] {
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}

fn run_insert_sweep(
    config: &Config,
    points: &[Vec<f32>],
    size: usize,
    sweep: Sweep,
    values: &[usize],
    output: &mut BufWriter<File>,
) -> Result<(), Box<dyn Error>> {
    for &value in values {
        let hnsw_params = config.insert_hnsw_params_for(sweep, value);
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

            let average_seconds = total_seconds / runs as f64;
            if total_seconds + average_seconds > config.max_seconds {
                break;
            }
        }

        let average_seconds = total_seconds / runs as f64;
        writeln!(
            output,
            "{},{value},{},{size},{},{runs},{},{},{},{},{},{},{average_seconds:.9},{total_seconds:.9}",
            sweep_as_str(sweep),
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
    }
    Ok(())
}

fn run_search_efconstruction(
    config: &Config,
    points: &[Vec<f32>],
    size: usize,
    query_count: usize,
    output: &mut BufWriter<File>,
) -> Result<(), Box<dyn Error>> {
    for &value in &config.search_efconstruction_values {
        let hnsw_params = config.search_hnsw_params_for(Sweep::EfConstruction, value);
        let index = build_index(config, points, hnsw_params);
        measure_and_write(
            output,
            config,
            points,
            size,
            query_count,
            Sweep::EfConstruction,
            value,
            hnsw_params,
            config.ef_search,
            &index,
        )?;
    }
    Ok(())
}

fn run_search_efsearch(
    config: &Config,
    points: &[Vec<f32>],
    size: usize,
    query_count: usize,
    output: &mut BufWriter<File>,
) -> Result<(), Box<dyn Error>> {
    let index = build_index(config, points, config.search_base_params);
    for &value in &config.search_efsearch_values {
        measure_and_write(
            output,
            config,
            points,
            size,
            query_count,
            Sweep::EfSearch,
            value,
            config.search_base_params,
            value,
            &index,
        )?;
    }
    Ok(())
}

fn run_search_m(
    config: &Config,
    points: &[Vec<f32>],
    size: usize,
    query_count: usize,
    output: &mut BufWriter<File>,
) -> Result<(), Box<dyn Error>> {
    for &value in &config.search_m_values {
        let hnsw_params = config.search_hnsw_params_for(Sweep::M, value);
        let index = build_index(config, points, hnsw_params);
        measure_and_write(
            output,
            config,
            points,
            size,
            query_count,
            Sweep::M,
            value,
            hnsw_params,
            config.ef_search,
            &index,
        )?;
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
    sweep: Sweep,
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
        sweep_as_str(sweep),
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
