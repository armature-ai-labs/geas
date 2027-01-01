// SPDX-License-Identifier: Apache-2.0
//! A small language-model engine for one person and one robot: the Qwen3.5 family, from a GGUF file, on ggml.
//!
//! Small on purpose. One model family, one conversation at a time, no Python. It runs as its own program
//! (`geas-llm`), so that whatever goes wrong here cannot take the robot's control loop or its stop with it.
//!
//! - [`tokenizer`]: text to numbers and back.
//! - [`model`]: the network, and what it remembers of the text so far.
//! - [`chat`]: a conversation as the text the model was trained on.
//! - [`guide`]: keeps a skill call well formed: a known skill, its own settings, allowed values.
//! - [`engine`]: the next answer, without reading again what has not changed.
//! - [`http`]: OpenAI's chat format on this computer only.
//! - [`picture`], [`eyes`]: a picture, and what Qwen3.5 makes of it.
//! - [`siglip`]: finds pictures by words. A model of its own, with its own tokenizer ([`spm`]).

pub mod chat;
pub mod engine;
pub mod eyes;
pub mod guide;
pub mod http;
pub mod model;
pub mod picture;
pub mod siglip;
pub mod spm;
pub mod tokenizer;
mod tower;
mod unicode;
