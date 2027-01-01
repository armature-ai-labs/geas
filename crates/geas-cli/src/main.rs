//! `geas`: train, evaluate, export and validate robot policies (Geas, Armature AI Labs).
//!
//! First version: one command over the pieces that already work. Training runs the MLX learner
//! (python/mlx_ppo.py, Apple GPU) or the PyTorch one (python/train.py); evaluation and ONNX export
//! run the existing PyTorch tools; validation runs the servo-model check and the env smoke test.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use geas_core::task_file::TaskFile;
use serde::{Deserialize, Serialize};

mod cloud;
mod map;
mod mcp;
mod operate;
mod recall;
mod robots;
mod sim;
mod tasks;

const MOTORS: &[&str] = &["hd1910", "xl330"];
const REPLICA_TRAINING: &str = "third_party/microduck-replica/software/training";
const ROBOTS: &str = "third_party/microduck-replica/software/training/src/mjlab_microduck/robot";

#[derive(Parser)]
#[command(
    name = "geas",
    version,
    about = "Train, evaluate, export and validate robot policies (Geas, Armature AI Labs)"
)]
struct Cli {
    /// Geas workspace folder (default: GEAS_ROOT, else found from the current folder, else ~/geas, else the geas binary's)
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Train a policy from a run config (TOML) and/or flags
    Train(TrainArgs),
    /// Score a checkpoint in the Rust sim (optionally also the replica sim) and render a replay
    Eval(EvalArgs),
    /// Export a checkpoint's actor to ONNX, checked against the PyTorch policy
    Export(ExportArgs),
    /// Run the checks: servo models vs the Python reference, and every task on both servos
    Validate,
    /// Paired transfer check: play a walking policy from the same episodes on CPU MuJoCo and on
    /// Geas GPU physics and test whether one engine makes falls more likely.
    /// geas transfer <model_N.npz> [--envs 1024] [--motor hd1910] [--json out.json] (--help for all)
    #[command(disable_help_flag = true)]
    Transfer {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Robot profiles: what each robot is, what it may be asked to do, and its limits
    Robots {
        #[command(subcommand)]
        cmd: Option<robots::RobotsCmd>,
    },
    /// Tasks: what a robot can be taught. List them, print one in full or check a file you changed
    Tasks {
        #[command(subcommand)]
        cmd: Option<tasks::TasksCmd>,
    },
    /// Make a project for your own task: projects/<name> with a task file and a run config
    New {
        /// Small letters, digits and dashes
        name: String,
        /// The task to start from (see `geas tasks`)
        #[arg(long, default_value = "velocity")]
        from: String,
    },
    /// Let an AI agent operate simulated robots: a Model Context Protocol server on stdin and stdout.
    /// For Claude Code: claude mcp add geas -- geas mcp
    Mcp {
        /// Walking checkpoint for the simulated microDuck (default: the newest packed for a duck)
        #[arg(long)]
        policy: Option<PathBuf>,
        /// Its servo model, hd1910 or xl330 (default: from the run's geas.toml)
        #[arg(long)]
        motor: Option<String>,
    },
    /// Talk to a simulated microDuck: a language model picks skills, Geas runs and measures them.
    /// A model file (Qwen3.5, .gguf) that Geas runs itself, one from Ollama or LM Studio, or, with the key in
    /// GEAS_MODEL_KEY, one in the cloud
    Operate {
        /// Walking checkpoint (default: the newest packed for a duck)
        #[arg(long)]
        policy: Option<PathBuf>,
        /// Its servo model, hd1910 or xl330 (default: from the run's geas.toml)
        #[arg(long)]
        motor: Option<String>,
        /// local, anthropic, openai, google or openrouter
        #[arg(long, default_value = "local")]
        provider: String,
        /// The model's name, as its service spells it, or a .gguf file
        #[arg(long, default_value = "")]
        model: String,
        /// Where a local model's server is
        #[arg(long, default_value = operate::llm::LOCAL[0].1)]
        url: String,
        /// Give the model the 20 test requests and judge where the duck ends up
        #[arg(long)]
        test: bool,
        /// With --test: have the model make a plan first, then run the plan
        #[arg(long, requires = "test")]
        plan_first: bool,
        /// Do a saved plan, by its file or its name on disk, without a model, and say how often it works
        #[arg(long, value_name = "PLAN")]
        plan: Option<PathBuf>,
        /// How often to ask each test request, or to do the plan
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        /// Requests and events as JSON lines, for the app
        #[arg(long, hide = true)]
        json: bool,
    },
    /// What a robot saw: bring in a recording, and ask when and where something was seen. It opens the pictures it
    /// finds and looks before it says yes
    Memory {
        #[command(subcommand)]
        cmd: recall::Cmd,
    },
    /// List training runs with their progress
    Runs {
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Check the setup: workspace, env library, Python environments, robot files
    Doctor,
    /// Create a workspace you can write to (default ~/geas) from the one geas was installed with
    /// (Homebrew or a release bundle), then run its setup
    Init {
        /// Where to create it (default ~/geas)
        dir: Option<PathBuf>,
        /// Skip the PyTorch environment (about 2 GB); training on a Mac still works
        #[arg(long)]
        no_torch: bool,
        /// Also set up the `geas serve` environment
        #[arg(long)]
        serve: bool,
        /// Only copy the files; run scripts/setup.sh later
        #[arg(long)]
        no_setup: bool,
    },
    /// Serve SmolVLA, pi0 (MLX) or pi0.5 (Rust on ggml) to LeRobot robot clients (async inference over gRPC).
    /// Options go to the server: geas serve --model <folder or HF id> [--port 8080] [--dtype ...]
    #[command(disable_help_flag = true)]
    Serve {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Cloud GPUs on your own JarvisLabs account (for `geas train --cloud jarvislabs`)
    Cloud {
        #[command(subcommand)]
        cmd: CloudCmd,
    },
    /// Several Macs training together (for `geas train --hosts`)
    Cluster {
        #[command(subcommand)]
        cmd: ClusterCmd,
    },
}

#[derive(Subcommand)]
enum ClusterCmd {
    /// Check the Macs (same Geas commit, SSH works) and measure the link: latency, all-reduce speed,
    /// and what each sync mode costs per training iteration
    Check {
        /// Comma-separated hosts reachable over SSH (this Mac first), e.g. localhost,friends-mac.local
        #[arg(long, required_unless_present = "procs")]
        hosts: Option<String>,
        /// Instead of hosts: this many processes on this Mac (to test the setup)
        #[arg(long)]
        procs: Option<u32>,
    },
}

#[derive(Subcommand)]
enum CloudCmd {
    /// Give JarvisLabs' CLI your API token (runs `jl setup`; the token stays in jl's config)
    Login {
        /// Read the token from stdin (one line) instead of jl's prompt; used by the desktop app
        #[arg(long)]
        token_stdin: bool,
    },
    /// Account balance and any Geas instances still running
    Status {
        #[arg(long)]
        json: bool,
    },
    /// GPU containers with price, vCPUs and the estimated time and cost of a training run
    Gpus {
        #[arg(long, default_value_t = 3000)]
        iters: u32,
        #[arg(long, default_value_t = 4096)]
        envs: u32,
        #[arg(long)]
        json: bool,
    },
    /// Destroy an instance (stops its billing)
    Destroy { id: i64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Learner {
    /// MLX on the Apple GPU (default on macOS)
    Mlx,
    /// rsl_rl PPO in PyTorch (MPS, CUDA or CPU)
    Torch,
}

/// The [train] table of a run config. Every field can also be given as a flag, which wins.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainCfg {
    task: Option<String>,
    motor: Option<String>,
    learner: Option<Learner>,
    envs: Option<u32>,
    iters: Option<u32>,
    seed: Option<u64>,
    lr: Option<f64>,
    save_interval: Option<u32>,
    /// Relative paths in a config file are relative to the workspace folder.
    resume: Option<PathBuf>,
    out: Option<PathBuf>,
    /// Physics backend: "cpu" (MuJoCo C, default) or "gpu" (Geas GPU physics, macOS, MLX learner)
    physics: Option<String>,
    /// Train on a cloud GPU instead of this machine: "jarvislabs" (your own account and API token)
    cloud: Option<String>,
    /// Cloud GPU type (default L4: 28 vCPUs, the best value for our CPU physics)
    gpu: Option<String>,
    /// Train across several Macs (MLX ring backend over SSH): comma-separated hosts, this Mac first
    hosts: Option<String>,
    /// Across Macs: "exact" (average gradients every minibatch; a cable or 10 GbE) or "light"
    /// (average weights once per iteration; fine over Wi-Fi)
    sync: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunConfig {
    name: Option<String>,
    notes: Option<String>,
    #[serde(default)]
    train: TrainCfg,
}

#[derive(Args)]
struct TrainArgs {
    /// Run config (TOML with a [train] table), e.g. configs/xl330-standup-smooth.toml, or a project folder
    config: Option<PathBuf>,
    #[arg(long)]
    task: Option<String>,
    #[arg(long)]
    motor: Option<String>,
    #[arg(long, value_enum)]
    learner: Option<Learner>,
    /// Parallel simulated robots
    #[arg(long)]
    envs: Option<u32>,
    /// Training iterations (24 steps per robot each)
    #[arg(long)]
    iters: Option<u32>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long)]
    lr: Option<f64>,
    #[arg(long)]
    save_interval: Option<u32>,
    /// Checkpoint to continue from (.npz for MLX, .pt for PyTorch)
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Output folder (default runs/<time>_<learner>_<task>_<motor>_<envs>)
    #[arg(long)]
    out: Option<PathBuf>,
    /// Physics backend: cpu (MuJoCo C) or gpu (Geas GPU physics on the Apple GPU)
    #[arg(long)]
    physics: Option<String>,
    /// Train on a cloud GPU with your own account: jarvislabs. Set the API token first with
    /// `geas cloud login` or the JL_API_KEY environment variable.
    #[arg(long)]
    cloud: Option<String>,
    /// Cloud GPU type (see `geas cloud gpus`; default L4)
    #[arg(long)]
    gpu: Option<String>,
    /// Cloud: stop, download and destroy the instance after this many hours
    #[arg(long, default_value_t = 4.0)]
    max_hours: f64,
    /// Cloud: do not ask before creating the instance
    #[arg(long)]
    yes: bool,
    /// Cloud: leave the instance running after the run (it keeps billing)
    #[arg(long)]
    keep: bool,
    /// Cloud: use a spot instance (about a third cheaper; JarvisLabs can take it back, and Geas then
    /// resumes on a new one from the last checkpoint it downloaded)
    #[arg(long)]
    spot: bool,
    /// Cloud: new instances to try after a spot instance is taken back
    #[arg(long, default_value_t = 3)]
    spot_retries: u32,
    /// Train across several Macs: comma-separated hosts reachable over SSH, this Mac first. Each
    /// Mac runs --envs robots on its own GPU; the workspace must be at the same path on every Mac.
    #[arg(long)]
    hosts: Option<String>,
    /// Instead of hosts: this many processes on this Mac (to test multi-Mac training on one Mac)
    #[arg(long)]
    procs: Option<u32>,
    /// Across Macs: exact (average gradients every minibatch; cable or 10 GbE) or light (average
    /// weights once per iteration; fine over Wi-Fi)
    #[arg(long)]
    sync: Option<String>,
    /// Print the resolved config and command without running
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct EvalArgs {
    /// Checkpoint (model_N.pt, or model_N.npz from an MLX run)
    checkpoint: PathBuf,
    /// Task (default: read from the run folder)
    #[arg(long)]
    task: Option<String>,
    /// Servo model (default: read from the run folder)
    #[arg(long)]
    motor: Option<String>,
    /// Output folder (default <run>/eval_<checkpoint>)
    #[arg(long)]
    out: Option<PathBuf>,
    /// Also score in the replica's mjlab sim (slower)
    #[arg(long)]
    replica: bool,
    #[arg(long, default_value_t = 64)]
    envs: u32,
}

#[derive(Args)]
struct ExportArgs {
    /// Checkpoint (model_N.pt, or model_N.npz from an MLX run)
    checkpoint: PathBuf,
    #[arg(long)]
    task: Option<String>,
    #[arg(long)]
    motor: Option<String>,
    /// ONNX file to write (default <run>/<checkpoint>.onnx); with --duck, the package zip
    #[arg(long)]
    out: Option<PathBuf>,
    /// Build a model package for the Armature Duck 2.0 (HD-1910) Studio import, checked first
    #[arg(long)]
    duck: bool,
    /// Model name shown in the duck's Studio (with --duck)
    #[arg(long)]
    name: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Cmd::Init { dir, no_torch, serve, no_setup } = cli.cmd {
        return match init(dir, no_torch, serve, no_setup) {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    // Built-in profiles need no workspace; a workspace's robots/ folder adds to them.
    if let Cmd::Robots { cmd } = cli.cmd {
        return match robots::run(find_root(cli.root).ok().as_deref(), cmd) {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    if let Cmd::Tasks { cmd } = cli.cmd {
        return match tasks::run(find_root(cli.root).ok().as_deref(), cmd) {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    if let Cmd::Mcp { policy, motor } = cli.cmd {
        return match mcp_server(find_root(cli.root).ok(), policy, motor) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    if let Cmd::Operate { policy, motor, provider, model, url, test, plan_first, plan, repeat, json } = cli.cmd {
        let done = find_root(cli.root).and_then(|root| {
            let (robots, _) = geas_robot::all(Some(&root.join("robots")));
            let robot = robots.into_iter().find(|r| r.id == "microduck").ok_or_else(|| anyhow::anyhow!("no microduck robot profile"))?;
            let files = duck_files(&root, policy, motor).map_err(|e| anyhow::anyhow!(e))?;
            if json {
                return operate::serve(&root, robot, &files).map(|_| true).map_err(|e| anyhow::anyhow!(e));
            }
            if let Some(p) = plan {
                return operate::test_plan(&root, robot, &files, &p, repeat.max(1)).map_err(|e| anyhow::anyhow!(e));
            }
            if model.is_empty() {
                bail!("say which model with --model, for example: geas operate --model qwen3.5:9b");
            }
            let m = if provider == "local" && model.ends_with(".gguf") {
                let f = [PathBuf::from(&model), root.join("models").join(&model)].into_iter().find(|f| f.is_file());
                operate::llm::Model::own(&f.ok_or_else(|| anyhow::anyhow!("{model} not found"))?.canonicalize()?)
            } else {
                operate::llm::Model::new(&provider, &model, &url, &std::env::var("GEAS_MODEL_KEY").unwrap_or_default()).map_err(|e| anyhow::anyhow!(e))?
            };
            if test {
                operate::test(&root, robot, &files, m, repeat.max(1), plan_first).map_err(|e| anyhow::anyhow!(e))
            } else {
                operate::chat(&root, robot, &files, vec![m]).map(|_| true).map_err(|e| anyhow::anyhow!(e))
            }
        });
        return match done {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::from(1),
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    if let Cmd::Memory { cmd } = cli.cmd {
        return match find_root(cli.root).and_then(|root| recall::run(&root, cmd).map_err(|e| anyhow::anyhow!(e))) {
            Ok(true) => ExitCode::SUCCESS,
            // Not seen: as grep says it.
            Ok(false) => ExitCode::from(1),
            Err(e) => {
                eprintln!("geas: {e:#}");
                ExitCode::from(2)
            }
        };
    }
    let result = find_root(cli.root.clone()).and_then(|root| match cli.cmd {
        Cmd::Train(a) => train(&root, a),
        Cmd::Eval(a) => eval(&root, a),
        Cmd::Export(a) => export(&root, a),
        Cmd::Validate => validate(&root),
        Cmd::Transfer { args } => transfer(&root, args),
        Cmd::Runs { limit } => runs(&root, limit),
        Cmd::Doctor => doctor(&root),
        Cmd::New { name, from } => tasks::new(&root, &name, &from),
        Cmd::Init { .. } | Cmd::Robots { .. } | Cmd::Tasks { .. } | Cmd::Mcp { .. } | Cmd::Memory { .. } | Cmd::Operate { .. } => unreachable!(),
        Cmd::Serve { args } => serve(&root, args),
        Cmd::Cloud { cmd } => match cmd {
            CloudCmd::Login { token_stdin: true } => cloud::login_stdin(),
            CloudCmd::Login { token_stdin: false } => cloud::login(),
            CloudCmd::Status { json: true } => cloud::status_json(),
            CloudCmd::Status { json: false } => cloud::status(),
            CloudCmd::Gpus { iters, envs, json: true } => cloud::gpus_json(iters, envs),
            CloudCmd::Gpus { iters, envs, json: false } => cloud::gpus(iters, envs),
            CloudCmd::Destroy { id } => cloud::destroy(id),
        },
        Cmd::Cluster { cmd: ClusterCmd::Check { hosts, procs } } => cluster_check(&root, hosts, procs),
    });
    match result {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("geas: {e:#}");
            ExitCode::from(2)
        }
    }
}

// ---------- workspace and tools ----------

fn is_root(p: &Path) -> bool {
    p.join("crates/geas-core/Cargo.toml").is_file()
}

/// The geas binary's real path: Homebrew runs it through a symlink in its bin folder.
fn this_exe() -> Result<PathBuf> {
    let p = std::env::current_exe()?;
    Ok(p.canonicalize().unwrap_or(p))
}

fn home_workspace() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("geas"))
}

fn find_root(given: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(r) = given.or_else(|| std::env::var_os("GEAS_ROOT").map(PathBuf::from)) {
        if !is_root(&r) {
            bail!(
                "{} is not a Geas workspace (no crates/geas-core)",
                r.display()
            );
        }
        return Ok(r.canonicalize()?);
    }
    if let Some(r) = std::env::current_dir().ok().and_then(|d| d.ancestors().find(|a| is_root(a)).map(Path::to_path_buf)) {
        return Ok(r);
    }
    if let Some(h) = home_workspace().filter(|h| is_root(h)) {
        return Ok(h);
    }
    if let Some(r) = this_exe().ok().and_then(|e| e.ancestors().find(|a| is_root(a)).map(Path::to_path_buf)) {
        return Ok(r);
    }
    bail!("could not find the Geas workspace; run `geas init`, run inside a workspace, pass --root or set GEAS_ROOT")
}

fn env_path(vars: &[&str]) -> Option<PathBuf> {
    vars.iter()
        .find_map(|v| std::env::var_os(v).map(PathBuf::from))
}

fn mlx_python(root: &Path) -> PathBuf {
    env_path(&["GEAS_MLX_PYTHON"]).unwrap_or_else(|| root.join(".venv-mlx/bin/python"))
}

fn torch_python(root: &Path) -> PathBuf {
    env_path(&["GEAS_TORCH_PYTHON", "ARMATURE_TORCH_PYTHON"])
        .unwrap_or_else(|| root.join(REPLICA_TRAINING).join(".venv/bin/python"))
}

/// A Python with numpy for the smoke test: GEAS_PYTHON, else the MLX venv, else python3.
fn numpy_python(root: &Path) -> PathBuf {
    env_path(&["GEAS_PYTHON"]).unwrap_or_else(|| {
        let p = mlx_python(root);
        if p.is_file() {
            p
        } else {
            PathBuf::from("python3")
        }
    })
}

fn exe_dir() -> Result<PathBuf> {
    Ok(this_exe()?
        .parent()
        .context("geas binary has no folder")?
        .to_path_buf())
}

fn core_lib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libgeas_core.dylib"
    } else if cfg!(windows) {
        "geas_core.dll"
    } else {
        "libgeas_core.so"
    }
}

fn need_file(p: &Path, what: &str, fix: &str) -> Result<()> {
    if !p.exists() {
        bail!("{what} not found at {}\n  fix: {fix}", p.display());
    }
    Ok(())
}

fn check_choice(kind: &str, v: &str, allowed: &[&str]) -> Result<()> {
    if !allowed.contains(&v) {
        bail!("unknown {kind} '{v}' (use one of: {})", allowed.join(", "));
    }
    Ok(())
}

fn show(cmd: &Command) -> String {
    let mut s = cmd.get_program().to_string_lossy().into_owned();
    for a in cmd.get_args() {
        let a = a.to_string_lossy();
        if a.contains(' ') {
            s += &format!(" '{a}'")
        } else {
            s += &format!(" {a}")
        }
    }
    s
}

fn run(cmd: &mut Command) -> Result<u8> {
    let status = cmd
        .status()
        .with_context(|| format!("could not start {}", show(cmd)))?;
    Ok(status.code().map(|c| c.clamp(0, 255) as u8).unwrap_or(1))
}

/// Flag paths are relative to the current folder; child tools may run elsewhere, so make them absolute.
fn abs(p: PathBuf) -> PathBuf {
    if p.is_absolute() {
        p
    } else {
        std::env::current_dir().map(|d| d.join(&p)).unwrap_or(p)
    }
}

fn git_commit(root: &Path) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

// ---------- train ----------

fn train(root: &Path, a: TrainArgs) -> Result<u8> {
    let mut file = RunConfig::default();
    let config = a.config.clone().map(|p| if p.is_dir() { p.join("train.toml") } else { p });
    if let Some(p) = &config {
        let text = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        file = toml::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
        // Relative paths in a config file are relative to the workspace.
        for path in [&mut file.train.resume, &mut file.train.out]
            .into_iter()
            .flatten()
        {
            if path.is_relative() {
                *path = root.join(&*path);
            }
        }
    }
    let f = file.train;
    let cloud_on = a.cloud.clone().or(f.cloud.clone());
    let default_learner = if cloud_on.is_some() {
        Learner::Torch
    } else if cfg!(target_os = "macos") {
        Learner::Mlx
    } else {
        Learner::Torch
    };
    // A path given as a flag counts from the current folder, one in a config file from the workspace.
    let from = if a.task.is_some() { std::env::current_dir()? } else { root.to_path_buf() };
    let spec = a.task.or(f.task).context("no task: give --task or set task in the config")?;
    let picked = tasks::resolve(Some(root), &spec, &from)?;
    let mut c = TrainCfg {
        task: Some(picked.arg()),
        motor: a.motor.or(f.motor),
        // A cloud run uses the PyTorch learner and CPU physics whatever the config file says
        // (it was written for this Mac); flags still win, and are checked below.
        learner: Some(
            a.learner
                .or(if cloud_on.is_some() { None } else { f.learner })
                .unwrap_or(default_learner),
        ),
        envs: Some(a.envs.or(f.envs).unwrap_or(4096)),
        iters: Some(a.iters.or(f.iters).unwrap_or(1000)),
        seed: Some(a.seed.or(f.seed).unwrap_or(42)),
        lr: Some(a.lr.or(f.lr).unwrap_or(1e-3)),
        save_interval: Some(a.save_interval.or(f.save_interval).unwrap_or(250)),
        resume: a.resume.map(abs).or(f.resume),
        physics: Some(
            a.physics
                .or(if cloud_on.is_some() { None } else { f.physics })
                .unwrap_or_else(|| "cpu".into()),
        ),
        out: a.out.map(abs).or(f.out),
        cloud: cloud_on.clone(),
        gpu: if cloud_on.is_some() { Some(a.gpu.clone().or(f.gpu.clone()).unwrap_or_else(|| "L4".into())) } else { None },
        hosts: a.hosts.clone().or(f.hosts.clone()).or(a.procs.map(|n| format!("local x{n}"))),
        sync: a.sync.clone().or(f.sync.clone()),
    };
    let task = picked.file.name.clone();
    let motor = c
        .motor
        .clone()
        .context("no servo model: give --motor or set motor in the config")?;
    check_choice("motor", &motor, MOTORS)?;
    let learner = c.learner.unwrap();
    if let Some(r) = &c.resume {
        need_file(r, "resume checkpoint", "check the path")?;
    }
    let lname = match (&c.cloud, learner) {
        (Some(_), _) => format!("jarvislabs-{}", c.gpu.clone().unwrap_or_default().to_lowercase()),
        (None, Learner::Mlx) => "mlx".to_string(),
        (None, Learner::Torch) => "torch".to_string(),
    };
    let out = c.out.clone().unwrap_or_else(|| {
        let t = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S");
        root.join("runs")
            .join(format!("{t}_{lname}_{task}_{motor}_{}", c.envs.unwrap()))
    });

    // The run keeps the whole task, so it can be repeated, scored and exported after the file it came
    // from has changed.
    if picked.path.is_some() {
        c.task = Some(out.join("task.toml").to_string_lossy().into_owned());
    }
    let task_arg = c.task.clone().unwrap();
    let (py, script) = match learner {
        Learner::Mlx => (mlx_python(root), root.join("python/mlx_ppo.py")),
        Learner::Torch => (torch_python(root), root.join("python/train.py")),
    };
    let mut cmd = Command::new(&py);
    cmd.arg(&script)
        .args(["--task", &task_arg, "--motor", &motor])
        .args([
            "--envs",
            &c.envs.unwrap().to_string(),
            "--iters",
            &c.iters.unwrap().to_string(),
        ])
        .args([
            "--seed",
            &c.seed.unwrap().to_string(),
            "--lr",
            &c.lr.unwrap().to_string(),
        ])
        .args(["--save-interval", &c.save_interval.unwrap().to_string()])
        .arg("--log-dir")
        .arg(&out);
    if learner == Learner::Mlx {
        cmd.arg("--torch-checkpoints").current_dir(root);
    } else {
        cmd.current_dir(root.join(REPLICA_TRAINING));
    }
    if let Some(r) = &c.resume {
        cmd.arg("--resume").arg(r);
    }
    let physics = c.physics.clone().unwrap();
    check_choice("physics", &physics, &["cpu", "gpu"])?;
    if let Some(p) = &c.cloud {
        check_choice("cloud", p, &["jarvislabs"])?;
        if learner != Learner::Torch {
            bail!("--cloud trains with the PyTorch learner on CUDA (use --learner torch or leave it out)");
        }
        if physics != "cpu" {
            bail!("--cloud uses MuJoCo C physics on the box's CPU cores (Geas GPU physics needs an Apple GPU)");
        }
        if let Some(r) = &c.resume {
            if r.extension().and_then(|e| e.to_str()) != Some("pt") {
                bail!("--cloud resumes from a PyTorch checkpoint (model_N.pt), not {}", r.display());
            }
        }
    }
    if physics == "gpu" {
        if learner != Learner::Mlx {
            anyhow::bail!("--physics gpu needs the MLX learner (Geas GPU physics is macOS only)");
        }
        cmd.args(["--physics", "gpu"]);
    }
    // Several Macs: mlx.launch starts one trainer per Mac over SSH, joined by MLX's ring backend.
    if let Some(h) = &c.hosts {
        if c.cloud.is_some() || learner != Learner::Mlx {
            bail!("--hosts trains with the MLX learner on Macs (not with --cloud or the PyTorch learner)");
        }
        let sync = c.sync.clone().unwrap_or_else(|| "exact".into());
        check_choice("sync", &sync, &["exact", "light"])?;
        cmd.args(["--sync", &sync]);
        let launch = py.with_file_name("mlx.launch");
        need_file(&launch, "MLX's launcher", "uv pip install --python .venv-mlx/bin/python mlx")?;
        let mut l = Command::new(&launch);
        l.args(["--backend", "ring"]);
        match a.procs {
            Some(n) => {
                l.args(["--hosts", "127.0.0.1", "-n", &n.max(2).to_string()]);
            }
            None => {
                l.args(["--hosts", h]);
            }
        }
        l.arg("--cwd").arg(root).arg("--").arg(&py);
        l.args(cmd.get_args());
        l.current_dir(root);
        cmd = l;
    }

    let resolved = RunConfig {
        name: file.name,
        notes: file.notes,
        train: TrainCfg {
            out: Some(out.clone()),
            ..c.clone()
        },
    };
    let record = format!(
        "# Written by geas {} at {} (workspace commit {})\n# command: {}\n{}",
        env!("CARGO_PKG_VERSION"),
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S %z"),
        git_commit(root).unwrap_or_else(|| "unknown".into()),
        show(&cmd),
        toml::to_string_pretty(&resolved)?
    );
    for w in &picked.file.warnings {
        eprintln!("geas: note: {w}");
    }
    if a.dry_run {
        println!("{record}");
        return Ok(0);
    }
    let keep_task = || -> Result<()> {
        fs::create_dir_all(&out)?;
        Ok(fs::write(out.join("task.toml"), picked.file.render())?)
    };
    if c.cloud.is_some() {
        // python/train.py's arguments as above, without the local paths (the box sets them).
        // The workspace is uploaded, so a task file goes along when it is inside it.
        let box_task = match &picked.path {
            None => task.clone(),
            Some(p) => p
                .strip_prefix(root.canonicalize()?)
                .ok()
                .context("a cloud run needs the task file inside the workspace, for example in projects/")?
                .to_string_lossy()
                .into_owned(),
        };
        let targs: Vec<String> = vec![
            "--task".into(), box_task, "--motor".into(), motor.clone(),
            "--envs".into(), c.envs.unwrap().to_string(), "--iters".into(), c.iters.unwrap().to_string(),
            "--seed".into(), c.seed.unwrap().to_string(), "--lr".into(), c.lr.unwrap().to_string(),
            "--save-interval".into(), c.save_interval.unwrap().to_string(),
        ];
        keep_task()?;
        fs::write(out.join("geas.toml"), &record)?;
        println!("geas: training {task} on {motor} on a JarvisLabs GPU, output {}", out.display());
        return cloud::train_jarvislabs(
            root,
            &out,
            &targs,
            c.iters.unwrap(),
            c.envs.unwrap(),
            &cloud::CloudOpts {
                gpu: c.gpu.clone().unwrap(),
                max_hours: a.max_hours,
                yes: a.yes,
                keep: a.keep,
                spot: a.spot,
                spot_retries: a.spot_retries,
                resume: c.resume.clone(),
            },
        );
    }
    need_file(&py, "Python for this learner", match learner {
        Learner::Mlx => "uv venv .venv-mlx --python 3.12 && uv pip install --python .venv-mlx/bin/python mlx numpy",
        Learner::Torch => "cd third_party/microduck-replica/software/training && uv sync",
    })?;
    keep_task()?;
    fs::write(out.join("geas.toml"), &record)?;
    println!(
        "geas: training {task} on {motor} with {lname}, output {}",
        out.display()
    );
    run(&mut cmd)
}

// ---------- cluster ----------

/// Each host over SSH (same commit, geas built), then MLX's all-reduce timed across them.
fn cluster_check(root: &Path, hosts: Option<String>, procs: Option<u32>) -> Result<u8> {
    let py = mlx_python(root);
    let launch = py.with_file_name("mlx.launch");
    need_file(&launch, "MLX's launcher", "uv pip install --python .venv-mlx/bin/python mlx")?;
    let here = git_commit(root).unwrap_or_else(|| "unknown".into());
    let mut bad = 0;
    if let Some(h) = &hosts {
        for host in h.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let remote = format!(
                "cd {} && git rev-parse --short HEAD && ./target/release/geas --version && test -x .venv-mlx/bin/python && echo mlx-ok",
                shell_quote(&root.to_string_lossy())
            );
            let out = Command::new("ssh")
                .args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, &remote])
                .output();
            match out {
                Ok(o) if o.status.success() => {
                    let t = String::from_utf8_lossy(&o.stdout);
                    let commit = t.lines().next().unwrap_or("").trim().to_string();
                    let same = commit == here;
                    println!("  {host}: commit {commit}{}, {}", if same { "" } else { " (differs from this Mac)" },
                             t.lines().nth(1).unwrap_or("geas missing").trim());
                    bad += usize::from(!same || !t.contains("mlx-ok"));
                }
                Ok(o) => {
                    println!("  {host}: FAILED: {}", String::from_utf8_lossy(&o.stderr).trim());
                    bad += 1;
                }
                Err(e) => {
                    println!("  {host}: could not run ssh: {e}");
                    bad += 1;
                }
            }
        }
        if bad > 0 {
            println!("geas: fix the hosts above first: passwordless SSH (ssh-copy-id), the workspace at {} on every Mac, the same commit, scripts/setup.sh run there", root.display());
            return Ok(1);
        }
    }
    let mut l = Command::new(&launch);
    l.args(["--backend", "ring"]);
    match (&hosts, procs) {
        (_, Some(n)) => {
            l.args(["--hosts", "127.0.0.1", "-n", &n.max(2).to_string()]);
        }
        (Some(h), None) => {
            l.args(["--hosts", h]);
        }
        (None, None) => unreachable!(),
    }
    l.arg("--cwd").arg(root).arg("--").arg(&py).arg(root.join("python/dist_bench.py"));
    let out = l.output().with_context(|| format!("could not start {}", show(&l)))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().find(|x| x.trim_start().starts_with('{')) else {
        println!("geas: the link test did not finish:\n{}{}", text, String::from_utf8_lossy(&out.stderr));
        return Ok(1);
    };
    let v: serde_json::Value = serde_json::from_str(line)?;
    let f = |k: &str| v[k].as_f64().unwrap_or(f64::NAN);
    println!("geas cluster: {} processes, all-reduce check {}", v["ranks"], if v["sum_check"].as_bool() == Some(true) { "ok" } else { "FAILED" });
    println!("  latency {:.2} ms; {:.1} MB policy update in {:.1} ms ({:.2} GB/s)", f("latency_ms"), f("policy_mb"), f("allreduce_ms"), f("effective_gb_s"));
    println!("  per training iteration: exact sync {:.0} ms, light sync {:.0} ms (an iteration is about 850 ms on an M2 Max)",
             f("exact_ms_per_iteration"), f("light_ms_per_iteration"));
    let pick = if f("exact_ms_per_iteration") < 100.0 { "exact" } else { "light" };
    println!("  suggested: --sync {pick}");
    Ok(0)
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

// ---------- serve ----------

fn serve_python(root: &Path) -> PathBuf {
    env_path(&["GEAS_SERVE_PYTHON"]).unwrap_or_else(|| root.join(".venv-serve/bin/python"))
}

/// `python -m geas_vla.serve` from the serving environment (MLX + LeRobot's protocol classes).
fn serve(root: &Path, mut args: Vec<String>) -> Result<u8> {
    let py = serve_python(root);
    need_file(
        &py,
        "Python for geas serve",
        "uv venv .venv-serve --python 3.12 && uv pip install --python .venv-serve/bin/python \"lerobot[async]==0.6.1\" mlx tokenizers huggingface_hub",
    )?;
    // Checkpoints by name from the models folder next to the workspace, unless given.
    let models = root.parent().map(|p| p.join("models"));
    if !args.iter().any(|a| a == "--models-dir") {
        if let Some(m) = models.filter(|m| m.is_dir()) {
            args.push("--models-dir".into());
            args.push(m.to_string_lossy().into_owned());
        }
    }
    let mut cmd = Command::new(&py);
    cmd.args(["-m", "geas_vla.serve"]).args(&args).current_dir(root.join("python"));
    run(&mut cmd)
}

/// `python/transfer_check.py` with the MLX environment's Python and this build's env library.
/// Paths in `args` are taken from the folder geas runs in.
fn transfer(root: &Path, args: Vec<String>) -> Result<u8> {
    let lib = exe_dir()?.join(core_lib_name());
    need_file(&lib, "geas-core library", "cargo build --release --workspace")?;
    let mut cmd = Command::new(numpy_python(root));
    cmd.arg(root.join("python/transfer_check.py"))
        .args(&args)
        .env("GEAS_CORE_LIB", &lib);
    run(&mut cmd)
}

/// The model, servo and walking policy for the simulated duck. `policy`: none takes the newest packed for a duck.
fn duck_files(root: &Path, policy: Option<PathBuf>, motor: Option<String>) -> Result<mcp::DuckFiles, String> {
    let policy = match policy {
        Some(p) => p,
        None => mcp::newest_walk(root, |p| task_motor(p, None, motor.clone()).ok())
            .ok_or("no walking checkpoint under runs/: train one (geas train configs/hd1910-walk-gpu.toml) or give --policy")?,
    };
    let (task, servo) = task_motor(&policy, None, motor.clone()).map_err(|e| format!("{e:#}"))?;
    let task = TaskFile::load(&task)?;
    if task.cfg.kind != geas_core::task::TaskKind::Velocity {
        return Err(format!("{} is a {} policy, not a walking one", policy.display(), task.name));
    }
    let robot_dir = root.join(ROBOTS);
    if !robot_dir.is_dir() {
        return Err("the robot model is not here: run scripts/setup.sh".into());
    }
    let params = if servo == "xl330" { root.join("params/xl330_m6.json") } else { robot_dir.join("hd1910/1910_m6.json") };
    eprintln!("geas: simulated microDuck walks with {} ({servo})", policy.display());
    Ok(mcp::DuckFiles { robot_dir, params, servo, straight_legs: task.cfg.straight_legs, policy })
}

/// `geas mcp`. Works without a workspace, with the simulated arm only: the duck needs the robot model
/// and a trained policy.
fn mcp_server(root: Option<PathBuf>, policy: Option<PathBuf>, motor: Option<String>) -> Result<()> {
    if let Some(p) = &policy {
        need_file(p, "walking checkpoint", "check the path given with --policy")?;
    }
    let (robots, broken) = geas_robot::all(root.as_ref().map(|r| r.join("robots")).as_deref());
    for (folder, why) in broken {
        eprintln!("geas: skipped {folder}: {why}");
    }
    let duck = root.ok_or_else(|| "it needs a Geas workspace (run geas init)".to_string()).and_then(|root| duck_files(&root, policy, motor));
    if let Err(why) = &duck {
        eprintln!("geas: no simulated microDuck: {why}");
    }
    mcp::Server::new(robots, duck, Box::new(std::io::stdout())).serve(std::io::stdin().lock());
    Ok(())
}

// ---------- eval and export ----------

/// Task and servo model for a checkpoint: flags, else the run folder's geas.toml or train_cfg.json.
fn task_motor(
    ckpt: &Path,
    task: Option<String>,
    motor: Option<String>,
) -> Result<(String, String)> {
    let dir = ckpt.parent().unwrap_or(Path::new("."));
    let given = task.map(|t| tasks::resolve(None, &t, &std::env::current_dir()?)).transpose()?;
    let (mut t, mut m) = (given.map(|t| t.arg()), motor);
    let from_run = t.is_none();
    if t.is_none() || m.is_none() {
        if let Ok(text) = fs::read_to_string(dir.join("geas.toml")) {
            if let Ok(rc) = toml::from_str::<RunConfig>(&text) {
                t = t.or(rc.train.task);
                m = m.or(rc.train.motor);
            }
        }
    }
    if t.is_none() || m.is_none() {
        if let Ok(text) = fs::read_to_string(dir.join("train_cfg.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                let get = |k: &str| v["args"][k].as_str().map(String::from);
                t = t.or(get("task"));
                m = m.or(get("motor"));
            }
        }
    }
    let t = t.context(
        "task unknown: give --task (no geas.toml or train_cfg.json next to the checkpoint)",
    )?;
    let m = m.context("servo model unknown: give --motor")?;
    // A run of someone's own task keeps the task beside its checkpoints, also when the run has moved.
    let kept = dir.join("task.toml");
    let t = if from_run && t.ends_with(".toml") && kept.is_file() { abs(kept).to_string_lossy().into_owned() } else { t };
    TaskFile::load(&t).map_err(anyhow::Error::msg)?;
    check_choice("motor", &m, MOTORS)?;
    Ok((t, m))
}

/// The name of a task given by name or file.
fn task_name(task: &str) -> String {
    TaskFile::load(task).map_or_else(|_| task.to_string(), |t| t.name)
}

/// The PyTorch checkpoint for `ckpt`: itself, the .pt next to an .npz, or a fresh conversion.
fn torch_checkpoint(root: &Path, ckpt: &Path, task: &str, motor: &str) -> Result<PathBuf> {
    need_file(ckpt, "checkpoint", "check the path")?;
    if ckpt.extension().and_then(|e| e.to_str()) != Some("npz") {
        return Ok(ckpt.to_path_buf());
    }
    let pt = ckpt.with_extension("pt");
    if pt.is_file() {
        return Ok(pt);
    }
    println!("geas: converting {} to PyTorch", ckpt.display());
    let code = run(Command::new(torch_python(root))
        .arg(root.join("python/mlx_to_torch.py"))
        .arg(ckpt)
        .args(["--task", task, "--motor", motor])
        .current_dir(root.join(REPLICA_TRAINING)))?;
    if code != 0 || !pt.is_file() {
        bail!("conversion to {} failed", pt.display());
    }
    Ok(pt)
}

fn eval(root: &Path, mut a: EvalArgs) -> Result<u8> {
    a.checkpoint = abs(a.checkpoint);
    a.out = a.out.map(abs);
    let (task, motor) = task_motor(&a.checkpoint, a.task, a.motor)?;
    need_file(
        &torch_python(root),
        "PyTorch Python (replica env)",
        "cd third_party/microduck-replica/software/training && uv sync",
    )?;
    let pt = torch_checkpoint(root, &a.checkpoint, &task, &motor)?;
    let stem = pt.file_stem().unwrap().to_string_lossy().into_owned();
    let out = a
        .out
        .unwrap_or_else(|| pt.parent().unwrap().join(format!("eval_{stem}")));
    let mut cmd = Command::new(torch_python(root));
    cmd.arg(root.join("python/studio_eval.py"))
        .args([
            "--task",
            &task,
            "--motor",
            &motor,
            "--envs",
            &a.envs.to_string(),
        ])
        .arg("--checkpoint")
        .arg(&pt)
        .arg("--output-dir")
        .arg(&out)
        .current_dir(root.join(REPLICA_TRAINING));
    if a.replica {
        cmd.arg("--replica");
    }
    println!(
        "geas: evaluating {stem} ({}, {motor}), output {}",
        task_name(&task),
        out.display()
    );
    run(&mut cmd)
}

fn export(root: &Path, mut a: ExportArgs) -> Result<u8> {
    a.checkpoint = abs(a.checkpoint);
    a.out = a.out.map(abs);
    let (task, motor) = task_motor(&a.checkpoint, a.task, a.motor)?;
    need_file(
        &torch_python(root),
        "PyTorch Python (replica env)",
        "cd third_party/microduck-replica/software/training && uv sync",
    )?;
    if a.duck && motor != "hd1910" {
        bail!("the Armature Duck 2.0 runs HD-1910 servos; this checkpoint was trained for {motor}");
    }
    let pt = torch_checkpoint(root, &a.checkpoint, &task, &motor)?;
    let stem = pt.file_stem().unwrap().to_string_lossy().into_owned();
    let onnx = if a.duck {
        pt.parent()
            .unwrap()
            .join(format!("duck_{stem}"))
            .join("policy.onnx")
    } else {
        a.out.clone().unwrap_or_else(|| pt.with_extension("onnx"))
    };
    println!("geas: exporting {} to {}", pt.display(), onnx.display());
    let code = run(Command::new(torch_python(root))
        .arg(root.join("python/export_onnx.py"))
        .args(["--task", &task, "--motor", &motor])
        .arg("--checkpoint")
        .arg(&pt)
        .arg("--onnx-file")
        .arg(&onnx)
        .current_dir(root.join(REPLICA_TRAINING)))?;
    if code != 0 || !a.duck {
        return Ok(code);
    }
    let zip = a
        .out
        .unwrap_or_else(|| pt.parent().unwrap().join(format!("{stem}-{}-duck.zip", task_name(&task))));
    let mut cmd = Command::new(torch_python(root));
    cmd.arg(root.join("python/duck_package.py"))
        .arg("--onnx")
        .arg(&onnx)
        .args([
            "--task",
            &task,
            "--motor",
            &motor,
            "--checkpoint",
            &pt.file_name().unwrap().to_string_lossy(),
        ])
        .arg("--out")
        .arg(&zip)
        .current_dir(root);
    if let Some(n) = &a.name {
        cmd.args(["--name", n]);
    }
    println!("geas: packaging for the duck: {}", zip.display());
    run(&mut cmd)
}

// ---------- init ----------

/// Copy `src` to `dst` (files, folders, symlinks), making everything writable by the user.
fn copy_tree(src: &Path, dst: &Path) -> Result<u64> {
    fs::create_dir_all(dst)?;
    let mut n = 0;
    for e in fs::read_dir(src)? {
        let e = e?;
        let (from, to) = (e.path(), dst.join(e.file_name()));
        let ft = e.file_type()?;
        if ft.is_symlink() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::read_link(&from)?, &to)?;
        } else if ft.is_dir() {
            n += copy_tree(&from, &to)?;
        } else {
            fs::copy(&from, &to)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut p = fs::metadata(&to)?.permissions();
                p.set_mode(p.mode() | 0o200);
                fs::set_permissions(&to, p)?;
            }
            n += 1;
        }
    }
    Ok(n)
}

fn init(dir: Option<PathBuf>, no_torch: bool, serve: bool, no_setup: bool) -> Result<u8> {
    let dst = match dir.or_else(home_workspace) {
        Some(d) => d,
        None => bail!("no HOME; pass the folder: geas init <folder>"),
    };
    if is_root(&dst) {
        println!("geas: {} is already a Geas workspace", dst.display());
    } else {
        if dst.exists() && fs::read_dir(&dst)?.next().is_some() {
            bail!("{} exists and is not empty; pick another folder", dst.display());
        }
        let src = this_exe()?
            .ancestors()
            .find(|a| is_root(a))
            .map(Path::to_path_buf)
            .context("this geas was not installed with a workspace (Homebrew or a release bundle)")?;
        if src.join(".git").exists() {
            bail!("this geas runs from a source checkout ({}); use that folder as the workspace", src.display());
        }
        let n = copy_tree(&src, &dst)?;
        println!("geas: copied {n} files from {} to {}", src.display(), dst.display());
    }
    if no_setup {
        println!("geas: next: {}/scripts/setup.sh", dst.display());
        return Ok(0);
    }
    let mut cmd = Command::new(dst.join("scripts/setup.sh"));
    if no_torch {
        cmd.arg("--no-torch");
    }
    if serve {
        cmd.arg("--serve");
    }
    cmd.current_dir(&dst);
    let code = run(&mut cmd)?;
    if code == 0 {
        println!("geas: workspace ready at {}; geas finds it from any folder", dst.display());
    }
    Ok(code)
}

// ---------- validate ----------

fn validate(root: &Path) -> Result<u8> {
    let bin = exe_dir()?;
    let bam = bin.join(if cfg!(windows) {
        "bam_check.exe"
    } else {
        "bam_check"
    });
    let lib = bin.join(core_lib_name());
    need_file(&bam, "bam_check", "cargo build --release --workspace")?;
    need_file(
        &lib,
        "geas-core library",
        "cargo build --release --workspace",
    )?;
    need_file(
        &root.join(ROBOTS),
        "microDuck robot files",
        "fetch the replica into third_party/microduck-replica",
    )?;
    let robots = root.join(ROBOTS);
    let checks: Vec<(&str, Command)> = vec![
        ("L1 servo model HD-1910 vs Python BAM", {
            let mut c = Command::new(&bam);
            c.arg(robots.join("hd1910/1910_m6.json"))
                .arg(root.join("tests/data/bam_ref_hd1910.json"));
            c
        }),
        ("L1 servo model XL330 vs Python BAM", {
            let mut c = Command::new(&bam);
            c.arg(root.join("params/xl330_m6.json"))
                .arg(root.join("tests/data/bam_ref_xl330.json"));
            c
        }),
        ("L2 every task on both servos (smoke)", {
            let mut c = Command::new(numpy_python(root));
            c.arg(root.join("tests/smoke_env.py"))
                .env("GEAS_CORE_LIB", &lib)
                .current_dir(root);
            c
        }),
    ];
    let mut failed = 0;
    let mut report = Vec::new();
    for (name, mut cmd) in checks {
        println!("\n== {name}");
        let ok = run(&mut cmd).map(|c| c == 0).unwrap_or_else(|e| {
            eprintln!("{e:#}");
            false
        });
        failed += usize::from(!ok);
        report.push((name, ok));
    }
    // L0 for the Apple GPU engine vs MuJoCo C (skipped without Metal): phase 0 kinematics + mass
    // matrix, phase 1a contact-free step, phase 1b collisions and constraint rows, phase 1c Newton
    // solver and the full step with contacts.
    let hum = root
        .join("crates/geas-gpu/models/humanoid.xml")
        .to_string_lossy()
        .to_string();
    let hum_args = |a: &[&str]| -> Vec<String> {
        let mut v: Vec<String> = vec![
            "--model".into(),
            hum.clone(),
            "--variant".into(),
            "raw".into(),
            "--z".into(),
            "0.1,1.3".into(),
        ];
        v.extend(a.iter().map(|x| x.to_string()));
        v
    };
    let mut gpu_checks: Vec<(&str, &str, Vec<String>)> = [
        (
            "gpu_check",
            "L0 GPU kinematics + mass matrix vs MuJoCo C",
            vec!["--worlds", "", "--check", "256"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "step_check",
            "L0 GPU contact-free step vs MuJoCo C",
            vec!["--worlds", "", "--check", "128"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "cons_check",
            "L0 GPU collisions + constraint rows vs MuJoCo C",
            vec!["--check", "512"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "solve_check",
            "L0 GPU Newton constraint solver vs MuJoCo C",
            vec!["--check", "512"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "full_check",
            "L0 GPU full step with contacts (first single kernel) vs MuJoCo C",
            vec!["--worlds", "", "--check", "512", "--single"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
        (
            "full_check",
            "L0 GPU split step (pre + solver kernels) vs MuJoCo C",
            vec!["--worlds", "", "--check", "512", "--split"]
                .into_iter()
                .map(String::from)
                .collect(),
        ),
    ]
    .into_iter()
    .collect();
    gpu_checks.push((
        "cons_check",
        "L0 GPU humanoid collisions (spheres, capsules, self contacts) vs MuJoCo C",
        hum_args(&["--check", "512"]),
    ));
    gpu_checks.push((
        "solve_check",
        "L0 GPU humanoid Newton solver (dense Hessian) vs MuJoCo C",
        hum_args(&["--check", "512"]),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU humanoid full step (first single kernel) vs MuJoCo C",
        hum_args(&["--worlds", "", "--check", "512", "--single"]),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU humanoid split step (pre + dense solver kernels) vs MuJoCo C",
        hum_args(&["--worlds", "", "--check", "512", "--split"]),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU fused one-kernel step (microDuck) vs MuJoCo C",
        ["--worlds", "", "--check", "512", "--fused"]
            .iter()
            .map(|x| x.to_string())
            .collect(),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU fused one-kernel step (humanoid) vs MuJoCo C",
        hum_args(&["--worlds", "", "--check", "512", "--fused"]),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU v4-shape two-kernel step, the default (microDuck) vs MuJoCo C",
        ["--worlds", "", "--check", "512", "--v4"]
            .iter()
            .map(|x| x.to_string())
            .collect(),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU v4-shape two-kernel step, the default (humanoid) vs MuJoCo C",
        hum_args(&["--worlds", "", "--check", "512", "--v4"]),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU v4-shape step with MuJoCo C's solver start (microDuck) vs MuJoCo C",
        ["--worlds", "", "--check", "512", "--v4", "--mjc-start"]
            .iter()
            .map(|x| x.to_string())
            .collect(),
    ));
    gpu_checks.push((
        "full_check",
        "L0 GPU v4-shape step with MuJoCo C's solver start (humanoid) vs MuJoCo C",
        hum_args(&["--worlds", "", "--check", "512", "--v4", "--mjc-start"]),
    ));
    gpu_checks.push((
        "servo_check",
        "L0 GPU servo model (BAM M6, HD-1910 and XL330) vs the CPU servo model",
        vec!["--worlds".to_string(), "4096".to_string()],
    ));
    gpu_checks.push((
        "sens_check",
        "L0 GPU reward sensors and accelerations with body randomisation vs MuJoCo C",
        vec!["--envs".to_string(), "1024".to_string()],
    ));
    gpu_checks.push((
        "mm_check",
        "L0 GPU mesh-mesh self collisions (GJK, EPA, multi-contact) vs MuJoCo C",
        vec!["--check".to_string(), "4096".to_string()],
    ));
    gpu_checks.push((
        "neighbour_check",
        "L0 GPU neighbour check: a world's result has the same bits whatever the other worlds hold",
        vec!["--envs".to_string(), "1000".to_string()],
    ));

    let mut gpu_report = Vec::new();
    for (exe, gpu_name, gargs) in &gpu_checks {
        let gpu = bin.join(if cfg!(windows) {
            format!("{exe}.exe")
        } else {
            exe.to_string()
        });
        println!("\n== {gpu_name}");
        let gpu_result = if gpu.is_file() {
            match Command::new(&gpu).args(gargs.iter()).output() {
                Ok(o) => {
                    let out = String::from_utf8_lossy(&o.stdout);
                    print!("{out}");
                    if !o.status.success() {
                        // Show why a check failed (panics and errors go to stderr).
                        let err = String::from_utf8_lossy(&o.stderr);
                        let tail: Vec<&str> = err.lines().rev().take(20).collect();
                        for line in tail.iter().rev() {
                            eprintln!("  {line}");
                        }
                    }
                    if out.contains("SKIP") && !out.contains("PASS") {
                        "SKIP"
                    } else if o.status.success() {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    "FAIL"
                }
            }
        } else {
            println!("{exe} not built (cargo build --release --workspace)");
            "SKIP"
        };
        failed += usize::from(gpu_result == "FAIL");
        gpu_report.push((gpu_result, gpu_name));
    }
    println!(
        "\nGeas validation ({})",
        git_commit(root).unwrap_or_else(|| "no git".into())
    );
    for (name, ok) in &report {
        println!("  {}  {name}", if *ok { "PASS" } else { "FAIL" });
    }
    for (r, n) in &gpu_report {
        println!("  {r}  {n}");
    }
    Ok(if failed == 0 { 0 } else { 1 })
}

// ---------- runs and doctor ----------

/// Last `n` bytes of a file as text.
fn tail(p: &Path, n: u64) -> Option<String> {
    let mut f = fs::File::open(p).ok()?;
    let len = f.metadata().ok()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(n))).ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn runs(root: &Path, limit: usize) -> Result<u8> {
    let dir = root.join("runs");
    let mut items: Vec<(std::time::SystemTime, PathBuf)> = fs::read_dir(&dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let p = e.path();
            let log = p.join("train.log");
            let m = log
                .metadata()
                .or_else(|_| e.metadata())
                .ok()?
                .modified()
                .ok()?;
            Some((m, p))
        })
        .collect();
    items.sort_by(|x, y| y.0.cmp(&x.0));
    println!(
        "{:<58} {:>13} {:>8}  {}",
        "run", "iteration", "reward", "updated"
    );
    for (t, p) in items.into_iter().take(limit) {
        let log = ["train.log", "train_log.txt"]
            .iter()
            .map(|n| p.join(n))
            .find(|x| x.is_file());
        // A live run only touches its log, so the log's time is the run's last update.
        let t = log
            .as_ref()
            .and_then(|l| l.metadata().ok()?.modified().ok())
            .unwrap_or(t);
        let text = log.and_then(|l| tail(&l, 16_384)).unwrap_or_default();
        let it = text.lines().rev().find_map(|l| {
            l.trim()
                .strip_prefix("Learning iteration ")
                .map(str::to_string)
        });
        let rew = text.lines().rev().find_map(|l| {
            l.trim()
                .strip_prefix("Mean reward:")
                .map(|s| s.trim().to_string())
        });
        let when: chrono::DateTime<chrono::Local> = t.into();
        println!(
            "{:<58} {:>13} {:>8}  {}",
            p.file_name().unwrap().to_string_lossy(),
            it.unwrap_or_else(|| "-".into()),
            rew.unwrap_or_else(|| "-".into()),
            when.format("%d %b %H:%M")
        );
    }
    Ok(0)
}

fn doctor(root: &Path) -> Result<u8> {
    let mark = |ok: bool| if ok { "ok  " } else { "MISS" };
    println!(
        "geas {}  workspace {} (commit {})",
        env!("CARGO_PKG_VERSION"),
        root.display(),
        git_commit(root).unwrap_or_else(|| "-".into())
    );
    let bin = exe_dir()?;
    let lib = bin.join(core_lib_name());
    println!(
        "{} geas-core library   {}",
        mark(lib.is_file()),
        lib.display()
    );
    let mlx = mlx_python(root);
    let mlx_v = Command::new(&mlx)
        .args(["-c", "import mlx.core as mx; print(mx.__version__)"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    println!(
        "{} MLX Python          {} {}",
        mark(mlx_v.is_some()),
        mlx.display(),
        mlx_v.map(|v| format!("(mlx {v})")).unwrap_or_default()
    );
    let tp = torch_python(root);
    println!(
        "{} PyTorch Python      {}",
        mark(tp.is_file()),
        tp.display()
    );
    let robots = root.join(ROBOTS);
    println!(
        "{} microDuck robots    {}",
        mark(robots.is_dir()),
        robots.display()
    );
    let configs = fs::read_dir(root.join("configs"))
        .map(|d| d.flatten().count())
        .unwrap_or(0);
    println!(
        "{} run configs         {} in configs/",
        mark(configs > 0),
        configs
    );
    Ok(0)
}
