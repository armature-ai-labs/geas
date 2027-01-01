// SPDX-License-Identifier: Apache-2.0
//! A robot's memory of what it saw, where and when.
//!
//! One folder holds one memory. It is made of *moments*: a time, and whatever is known of a place, a line of
//! text, a picture and a vector to search by. New moments go to a small journal first, so that a crash loses
//! nothing; every 64 of them become one file. Forgetting writes that file again without the moment.
//!
//! It knows nothing about Geas or any particular robot. Use it from Rust ([`Memory`]), from any language through
//! the `geas-memory` program, or read its Lance files with Lance's own Python package.
//!
//! What it finds is what was *stored*, closest first. It never says whether a thing was really there: with a
//! vector search something always comes back. Look at the picture before you say so.

mod files;
mod journal;
#[cfg(feature = "lance")]
mod lance;
mod plain;
mod store;

pub use files::Kind;
pub use store::{Hit, Look, Memory, Stats};

use serde::{Deserialize, Serialize};

/// Something went wrong, in words for a person.
#[derive(Debug)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub(crate) fn err<T>(why: impl Into<String>) -> Result<T> {
    Err(Error(why.into()))
}
/// Adds what we were doing to an error from elsewhere.
pub(crate) trait During<T> {
    fn during(self, what: &str) -> Result<T>;
}
impl<T, E: std::fmt::Display> During<T> for std::result::Result<T, E> {
    fn during(self, what: &str) -> Result<T> {
        self.map_err(|e| Error(format!("{what}: {e}")))
    }
}

/// What is known about a moment, without its picture and vector.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Moment {
    /// Given by the memory when it is stored. Later moments have larger numbers; a number is not used again.
    pub id: u64,
    /// Seconds since 1970, UTC.
    pub time: f64,
    /// Where the camera (or the robot) was, in metres, if it knew.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub place: Option<[f64; 3]>,
    /// Which map `place` belongs to. Places on different maps are never compared.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub map: String,
    /// Your own word for what sort of moment it is, such as "view" or "step".
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kind: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// Whether a person or a measurement confirmed `text`. A model's description of a picture is not confirmed.
    pub checked: bool,
    /// Anything else, as JSON.
    #[serde(skip_serializing_if = "serde_json::Value::is_null")]
    pub facts: serde_json::Value,
    /// How large its picture is; 0 if it has none. Filled in when it is stored.
    pub picture_bytes: u64,
}

/// A moment with everything that belongs to it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Whole {
    pub moment: Moment,
    pub vector: Option<Vec<f32>>,
    /// The picture's file, as it is (JPEG or PNG).
    pub picture: Option<Vec<u8>>,
}
