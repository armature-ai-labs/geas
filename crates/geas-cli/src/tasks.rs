// SPDX-License-Identifier: Apache-2.0
//! `geas tasks` and `geas new`: what a robot can be taught, in files (docs/task-files.md).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use geas_core::task::TaskKind;
use geas_core::task_file::{builtin_names, is_name, kind_name, TaskFile};

#[derive(Subcommand)]
pub enum TasksCmd {
    /// List the tasks that come with Geas and the ones in this workspace's projects/ folder (the default)
    List {
        #[arg(long)]
        json: bool,
    },
    /// Print a whole task with every setting explained, also the ones it takes from its base
    Show {
        /// A task's name, its project folder or its file
        task: String,
    },
    /// Check a task file and say what is wrong with it
    Check {
        /// A task's name, its project folder or its file
        task: String,
    },
}

pub struct Task {
    pub file: TaskFile,
    /// The file it came from; none for a built-in task.
    pub path: Option<PathBuf>,
}

impl Task {
    /// What the tools take after --task.
    pub fn arg(&self) -> String {
        self.path.as_ref().map_or_else(|| self.file.name.clone(), |p| p.to_string_lossy().into_owned())
    }
}

/// A task by built-in name, project name, project folder or file. Relative paths count from `from`.
pub fn resolve(root: Option<&Path>, spec: &str, from: &Path) -> Result<Task> {
    let as_file = |p: PathBuf| -> Result<Task> {
        let p = p.canonicalize().with_context(|| p.display().to_string())?;
        let file = TaskFile::load(&p.to_string_lossy()).map_err(anyhow::Error::msg)?;
        Ok(Task { file, path: Some(p) })
    };
    if spec.ends_with(".toml") {
        return as_file(from.join(spec));
    }
    if let Some(file) = TaskFile::builtin(spec) {
        return Ok(Task { file, path: None });
    }
    let folders = [Some(from.join(spec)), root.map(|r| r.join("projects").join(spec))];
    if let Some(p) = folders.into_iter().flatten().map(|d| d.join("task.toml")).find(|p| p.is_file()) {
        return as_file(p);
    }
    bail!("unknown task '{spec}': see `geas tasks`, or make one with `geas new {spec}`")
}

/// Does this checkpoint's task (a name or a file) make the robot walk?
pub fn is_walk(task: &str) -> bool {
    TaskFile::load(task).is_ok_and(|t| t.cfg.kind == TaskKind::Velocity)
}

/// The workspace's own tasks: file and task, or why it cannot be read.
fn projects(root: &Path) -> Vec<(PathBuf, Result<TaskFile, String>)> {
    let mut found: Vec<PathBuf> = fs::read_dir(root.join("projects"))
        .map(|d| d.flatten().map(|e| e.path().join("task.toml")).filter(|p| p.is_file()).collect())
        .unwrap_or_default();
    found.sort();
    found.into_iter().map(|p| (p.clone(), TaskFile::load(&p.to_string_lossy()))).collect()
}

pub fn run(root: Option<&Path>, cmd: Option<TasksCmd>) -> Result<u8> {
    let here = std::env::current_dir()?;
    match cmd.unwrap_or(TasksCmd::List { json: false }) {
        TasksCmd::Show { task } => print!("{}", resolve(root, &task, &here)?.file.render()),
        TasksCmd::Check { task } => {
            let t = resolve(root, &task, &here)?.file;
            for w in &t.warnings {
                println!("note: {w}");
            }
            let base = t.base.as_ref().map(|b| format!(", built on {b}")).unwrap_or_default();
            println!("ok: {} ({} task{base})", t.name, kind_name(t.cfg.kind));
        }
        TasksCmd::List { json } => {
            let mine = root.map(projects).unwrap_or_default();
            let builtin = builtin_names().filter_map(TaskFile::builtin);
            if json {
                let mut all: Vec<_> = builtin.map(|t| t.info()).collect();
                for (p, t) in mine {
                    let mut v = t.map_or_else(|e| serde_json::json!({ "error": e }), |t| t.info());
                    v["file"] = serde_json::json!(p);
                    v["builtin"] = false.into();
                    all.push(v);
                }
                println!("{}", serde_json::to_string(&all)?);
                return Ok(0);
            }
            let line = |t: &TaskFile| println!("{:<16} {:<7} {}", t.name, kind_name(t.cfg.kind), t.title);
            builtin.for_each(|t| line(&t));
            for (_, t) in &mine {
                match t {
                    Ok(t) => line(t),
                    Err(e) => println!("\nThis task file cannot be used:\n  {e}"),
                }
            }
            println!("\nSee one in full: geas tasks show <task>. Make your own: geas new <name> --from <task>");
        }
    }
    Ok(0)
}

/// `geas new`: a project folder with a task that builds on another, and a run config.
pub fn new(root: &Path, name: &str, from: &str) -> Result<u8> {
    if TaskFile::builtin(name).is_some() {
        bail!("{name} is the name of a task that comes with Geas; choose another");
    }
    if !is_name(name) {
        bail!("a name has small letters, digits and dashes only, like slow-walk");
    }
    let base = resolve(Some(root), from, &std::env::current_dir()?)?;
    let dir = root.join("projects").join(name);
    if dir.exists() {
        bail!("{} is already there", dir.display());
    }
    // A base in another project is named by its path from the new folder.
    let base_ref = match &base.path {
        None => base.file.name.clone(),
        Some(p) => {
            let projects = root.join("projects").canonicalize().unwrap_or_default();
            match p.strip_prefix(&projects) {
                Ok(rel) => format!("../{}", rel.to_string_lossy().replace('\\', "/")),
                Err(_) => p.to_string_lossy().into_owned(),
            }
        }
    };
    let q = |s: &str| toml::Value::String(s.into()).to_string();
    let example = match base.file.cfg.kind {
        TaskKind::Velocity => "# [rewards.foot_slip]\n# weight = -0.3\n#\n# [commands]\n# forward = [0.0, 0.3]\n",
        TaskKind::StandUp => "# [rewards.joint_speed_limit]\n# weight = -0.02\n# above = 4.0\n",
    };
    let task = format!(
        "# Only what is different from {b}. See every setting with: geas tasks show {name}\n\
         # Check this file with: geas tasks check {name}\n\
         schema = 1\nname = {n}\ntitle = {t}\nbase = {r}\n\n# For example:\n{example}",
        b = base.file.name, n = q(name), t = q(&format!("{}, my version", base.file.title)), r = q(&base_ref),
    );
    let train = format!(
        "# Start with: geas train projects/{name}\nname = {n}\n\n[train]\ntask = {f}\nmotor = \"hd1910\"\nenvs = 4096\niters = {i}\nseed = 1\n{p}",
        n = q(name), f = q(&format!("projects/{name}/task.toml")), i = base.file.iterations,
        p = if cfg!(target_os = "macos") { "physics = \"gpu\"\n" } else { "" },
    );
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("task.toml"), task)?;
    fs::write(dir.join("train.toml"), train)?;
    if let Err(e) = TaskFile::load(&dir.join("task.toml").to_string_lossy()) {
        fs::remove_dir_all(&dir)?;
        bail!("{e}");
    }
    println!("geas: made projects/{name}, built on {}", base.file.name);
    println!("  1. change projects/{name}/task.toml\n  2. geas tasks check {name}\n  3. geas train projects/{name}");
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_project_can_be_read_by_name_folder_and_file() {
        let root = std::env::temp_dir().join(format!("geas-new-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        assert_eq!(new(&root, "my-walk", "velocity-real").unwrap(), 0);
        for spec in ["my-walk", "projects/my-walk", "projects/my-walk/task.toml"] {
            let t = resolve(Some(&root), spec, &root).unwrap();
            assert_eq!((t.file.name.as_str(), t.file.base.as_deref()), ("my-walk", Some("velocity-real")), "{spec}");
            assert!(is_walk(&t.arg()));
        }
        // A project can build on another project.
        assert_eq!(new(&root, "slower", "my-walk").unwrap(), 0);
        assert_eq!(resolve(Some(&root), "slower", &root).unwrap().file.base.as_deref(), Some("../my-walk/task.toml"));
        // Nothing is overwritten, and a refused name leaves nothing behind.
        assert!(new(&root, "my-walk", "velocity").is_err());
        assert!(new(&root, "velocity", "standup").is_err());
        assert!(new(&root, "../out", "velocity").is_err());
        assert!(new(&root, "Loud Name", "velocity").is_err());
        let mut left: Vec<_> = fs::read_dir(root.join("projects")).unwrap().flatten().map(|e| e.file_name()).collect();
        left.sort();
        assert_eq!(left, ["my-walk", "slower"]);
        assert!(!root.join("out").exists());
        fs::remove_dir_all(&root).unwrap();
    }
}
