// SPDX-License-Identifier: Apache-2.0
//! `geas robots`: list, show and check robot profiles (docs/robot-profiles.md).

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use clap::Subcommand;
use geas_robot::Robot;

#[derive(Subcommand)]
pub enum RobotsCmd {
    /// List the robots Geas knows (the default)
    List,
    /// Print what an AI agent is told about a robot: its guide, limits, commands and sensors
    Show {
        /// Robot id, e.g. microduck or so101
        id: String,
        /// The whole profile as JSON
        #[arg(long)]
        json: bool,
    },
    /// Check a profile folder (robot.toml and ROBOT.md) before using it
    Check { folder: PathBuf },
}

/// `root`: the workspace, when there is one. Its `robots/` folder adds to the built-in profiles.
pub fn run(root: Option<&Path>, cmd: Option<RobotsCmd>) -> Result<u8> {
    if let Some(RobotsCmd::Check { folder }) = &cmd {
        return match Robot::load(folder) {
            Ok(r) => {
                println!("ok: {} ({}), {} joints, {} commands", r.name, r.id, r.joints.len(), r.commands.len());
                Ok(0)
            }
            Err(e) => bail!("{}\n{e}", folder.display()),
        };
    }
    let (robots, broken) = geas_robot::all(root.map(|r| r.join("robots")).as_deref());
    for (folder, why) in &broken {
        eprintln!("skipped {folder}\n{why}\n");
    }
    match cmd {
        Some(RobotsCmd::Show { id, json }) => {
            let Some(r) = robots.iter().find(|r| r.id == id) else {
                let known: Vec<&str> = robots.iter().map(|r| r.id.as_str()).collect();
                bail!("no robot \"{id}\"; known: {}", known.join(", "));
            };
            if json {
                println!("{}", serde_json::to_string_pretty(r)?);
            } else {
                print!("{}", r.brief());
            }
        }
        _ => {
            for r in &robots {
                println!("{:<12} {:<14} {} joints  {}", r.id, r.name, r.joints.len(), r.about);
            }
            println!("\ngeas robots show <id> prints what an AI agent is told about it.");
        }
    }
    Ok(0)
}
