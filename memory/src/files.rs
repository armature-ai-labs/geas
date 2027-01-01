// SPDX-License-Identifier: Apache-2.0
//! How a group of moments is kept on disk once the journal is full. Two ways, behind one interface.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[cfg(not(feature = "lance"))]
use crate::err;
use crate::{During, Result, Whole};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// One `.lance` file for each group: pictures, vectors and text together. Python reads it as it is.
    Lance,
    /// One folder for each group: a text file, and every picture as a picture file.
    Plain,
}

/// One group of moments, in the order they were stored.
pub(crate) trait Files {
    fn ending(&self) -> &'static str;
    /// Writes a new group at `at`, which does not exist. Everything has reached the disk when it returns.
    fn write(&self, at: &Path, group: &[Whole], model: &str) -> Result<()>;
    /// Everything but the pictures.
    fn index(&self, at: &Path) -> Result<Vec<Whole>>;
    fn picture(&self, at: &Path, row: usize, id: u64) -> Result<Option<Vec<u8>>>;
    /// Puts `keep` in place of what is at `at`. After a crash either the old or the new group is there.
    fn replace(&self, at: &Path, keep: &[Whole], model: &str) -> Result<()>;
    fn remove(&self, at: &Path) -> Result<()>;
}

pub(crate) fn of(kind: Kind) -> Result<Box<dyn Files>> {
    match kind {
        Kind::Plain => Ok(Box::new(crate::plain::Plain)),
        #[cfg(feature = "lance")]
        Kind::Lance => Ok(Box::new(crate::lance::Lance::new()?)),
        #[cfg(not(feature = "lance"))]
        Kind::Lance => err("this memory is made of Lance files, and this program was built without them"),
    }
}

/// A name next to `at` for something half written. Whatever has this ending is thrown away on opening.
pub(crate) fn half(at: &Path) -> PathBuf {
    let mut n = at.file_name().unwrap_or_default().to_os_string();
    n.push(".half");
    at.with_file_name(n)
}

/// Makes sure that a new, renamed or deleted name in `folder` has reached the disk.
pub(crate) fn settle(folder: &Path) -> Result<()> {
    #[cfg(unix)]
    match File::open(folder).and_then(|d| d.sync_all()) {
        // Some network and shared folders cannot do this. The files themselves are saved.
        Err(e) if !matches!(e.kind(), std::io::ErrorKind::Unsupported | std::io::ErrorKind::InvalidInput) => return Err(e).during("could not save the folder"),
        _ => {}
    }
    let _ = folder;
    Ok(())
}

/// Writes a whole file so that after a crash either the old or the new one is there.
pub(crate) fn put(at: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let h = half(at);
    let what = format!("could not write {}", at.display());
    let mut f = File::create(&h).during(&what)?;
    f.write_all(bytes).and_then(|_| f.sync_all()).during(&what)?;
    fs::rename(&h, at).during(&what)?;
    settle(at.parent().unwrap_or(Path::new(".")))
}
