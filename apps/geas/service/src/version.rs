// SPDX-License-Identifier: Apache-2.0
//! Which Geas this is, and whether there is a newer one. The update check reads GitHub Releases of the public
//! repository: no account, nothing sent but the request itself, and only when the user allows it.

use std::cmp::Ordering;
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};

pub const REPO: &str = "armature-ai-labs/geas";

/// What this build is. `tag` only when the Release workflow made it.
#[derive(Clone, Debug, Default)]
pub struct Build {
    pub version: String,
    pub commit: Option<String>,
    pub built: Option<String>,
    pub tag: Option<String>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    // Numbers sort before words.
    Num(u64),
    Word(String),
}

fn parse(v: &str) -> Option<([u64; 3], Vec<Part>)> {
    let v = v.strip_prefix('v').unwrap_or(v);
    let (core, pre) = v.split_once('-').map_or((v, None), |(c, p)| (c, Some(p)));
    let n: Vec<u64> = core.split('.').map(|x| x.parse().ok().filter(|_| x.bytes().all(|b| b.is_ascii_digit()))).collect::<Option<_>>()?;
    let pre = match pre {
        None => Vec::new(),
        Some(p) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-') => {
            p.split('.').map(|x| x.parse().map_or_else(|_| Part::Word(x.into()), Part::Num)).collect()
        }
        Some(_) => return None,
    };
    Some((n.try_into().ok()?, pre))
}

/// Is version `a` newer than `b`? Semantic version order: 0.3.0-beta.1 comes before 0.3.0.
pub fn newer(a: &str, b: &str) -> bool {
    let (Some((a, ap)), Some((b, bp))) = (parse(a), parse(b)) else { return false };
    let pre = match (ap.is_empty(), bp.is_empty()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => ap.cmp(&bp),
    };
    a.cmp(&b).then(pre) == Ordering::Greater
}

impl Build {
    /// release or pre-release for builds with a tag; development for all others.
    pub fn channel(&self) -> &'static str {
        match (&self.tag, parse(&self.version)) {
            (None, _) => "development",
            (Some(_), Some((_, pre))) if !pre.is_empty() => "pre-release",
            _ => "release",
        }
    }

    pub fn about(&self, changelog: &Path) -> Value {
        let text = std::fs::read_to_string(changelog).unwrap_or_default();
        let dev = self.channel() == "development";
        json!({
            "version": self.version, "channel": self.channel(), "commit": self.commit, "built": self.built, "tag": self.tag,
            "releases_url": format!("https://github.com/{REPO}/releases"),
            "whats_new": changelog_section(&text, &self.version),
            // Merged since the last release, not in one yet.
            "unreleased": if dev { changelog_section(&text, "Unreleased").filter(|s| !s.is_empty()) } else { None },
        })
    }

    /// The newest published release. Pre-releases count only if this build is one, or a development build.
    pub fn latest(&self, releases: &Value) -> Option<Value> {
        let pre_too = self.channel() != "release";
        let mut best: Option<(String, &Value)> = None;
        for r in releases.as_array()? {
            let yes = |k: &str| r[k].as_bool() == Some(true);
            let Some(tag) = r["tag_name"].as_str() else { continue };
            let v = tag.strip_prefix('v').unwrap_or(tag);
            if yes("draft") || (yes("prerelease") && !pre_too) || parse(v).is_none() {
                continue;
            }
            if best.as_ref().is_none_or(|b| newer(v, &b.0)) {
                best = Some((v.to_string(), r));
            }
        }
        best.map(|(v, r)| {
            let tag = &r["tag_name"];
            let page = format!("https://github.com/{REPO}/releases/tag/{}", tag.as_str().unwrap_or(""));
            json!({ "version": v, "tag": tag, "url": r["html_url"].as_str().unwrap_or(&page),
                    "notes": changes_only(r["body"].as_str().unwrap_or("")), "published": r["published_at"],
                    "prerelease": r["prerelease"].as_bool() == Some(true) })
        })
    }
}

/// The lines under `## [version]`, up to the next `## [`.
pub fn changelog_section(text: &str, version: &str) -> Option<String> {
    let head = format!("## [{version}]");
    let mut lines = text.lines().skip_while(|l| !l.starts_with(&head));
    lines.next()?;
    Some(lines.take_while(|l| !l.starts_with("## [")).collect::<Vec<_>>().join("\n").trim().to_string())
}

/// A release's notes without the download instructions the Release workflow adds after a `---` line.
fn changes_only(body: &str) -> String {
    body.lines().take_while(|l| l.trim_end() != "---").collect::<Vec<_>>().join("\n").trim().to_string()
}

/// The list of releases from GitHub, as text.
pub fn fetch_releases(version: &str) -> Result<String, String> {
    let agent = ureq::Agent::new_with_config(ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(8))).build());
    agent
        .get(format!("https://api.github.com/repos/{REPO}/releases?per_page=20"))
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", format!("Geas/{version}"))
        .call()
        .and_then(|mut r| r.body_mut().read_to_string())
        .map_err(|e| e.to_string())
}
