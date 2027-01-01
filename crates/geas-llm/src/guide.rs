// SPDX-License-Identifier: Apache-2.0
//! Keeps a skill call well formed. Once the model starts one, every next token must leave the call possible: a
//! skill that exists, settings that skill has, each once, values of the right kind, and none missing that it needs.
//! What the values mean is still for the skill to check.

use serde_json::{json, Map, Value};

#[derive(Clone, Debug)]
enum Kind {
    OneOf(Vec<String>),
    Number,
    Text,
}

#[derive(Clone, Debug)]
pub struct Skill {
    name: String,
    settings: Vec<(String, Kind, bool)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fit {
    No,
    /// So far so good.
    Partly,
    Whole,
}

/// Longest text a setting may hold.
const LONGEST: usize = 600;

impl Skill {
    /// From OpenAI's description of a tool.
    pub fn read(tool: &Value) -> Option<Self> {
        let f = &tool["function"];
        let needed: Vec<&str> = f["parameters"]["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let settings = f["parameters"]["properties"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, p)| {
                let kind = match (p["enum"].as_array(), p["type"].as_str()) {
                    (Some(v), _) => Kind::OneOf(v.iter().map(|x| x.as_str().map_or_else(|| x.to_string(), String::from)).collect()),
                    (None, Some("number" | "integer")) => Kind::Number,
                    (None, Some("boolean")) => Kind::OneOf(vec!["true".into(), "false".into()]),
                    _ => Kind::Text,
                };
                (k.clone(), kind, needed.contains(&k.as_str()))
            })
            .collect();
        Some(Self { name: f["name"].as_str()?.into(), settings })
    }
}

/// Take `lit` off the front of `t`. Err says whether `t` ended in the middle of it.
fn take<'a>(t: &'a str, lit: &str) -> Result<&'a str, Fit> {
    match t.strip_prefix(lit) {
        Some(rest) => Ok(rest),
        None if lit.starts_with(t) => Err(Fit::Partly),
        None => Err(Fit::No),
    }
}

/// Like [`take`] for the first that is there, or could still come.
fn take_one<'a, 'b>(t: &'a str, all: impl Iterator<Item = (&'b str, String)>) -> Result<(&'b str, &'a str), Fit> {
    let mut fit = Fit::No;
    for (k, lit) in all {
        match take(t, &lit) {
            Ok(rest) => return Ok((k, rest)),
            Err(Fit::Partly) => fit = Fit::Partly,
            Err(_) => {}
        }
    }
    Err(fit)
}

const END: &str = "\n</parameter>\n";

/// Read a call from the text after `<tool_call>`.
fn read(skills: &[Skill], t: &str) -> Result<(String, Value), Fit> {
    let t = take(t, "\n<function=")?;
    let (name, mut t) = take_one(t, skills.iter().map(|s| (s.name.as_str(), format!("{}>\n", s.name))))?;
    let skill = skills.iter().find(|s| s.name == name).unwrap();
    let mut args = Map::new();
    loop {
        let left = skill.settings.iter().filter(|s| !args.contains_key(&s.0));
        let may_end = !left.clone().any(|s| s.2);
        let next = take_one(t, left.map(|s| (s.0.as_str(), format!("<parameter={}>\n", s.0))).chain(may_end.then(|| ("", "</function>\n</tool_call>".to_string()))))?;
        if next.0.is_empty() {
            return if next.1.is_empty() { Ok((name.into(), Value::Object(args))) } else { Err(Fit::No) };
        }
        let kind = &skill.settings.iter().find(|s| s.0 == next.0).unwrap().1;
        t = next.1;
        let value = match kind {
            Kind::OneOf(all) => {
                let (v, rest) = take_one(t, all.iter().map(|v| (v.as_str(), format!("{v}{END}"))))?;
                t = rest;
                match v {
                    "true" => json!(true),
                    "false" => json!(false),
                    v => json!(v),
                }
            }
            Kind::Number => {
                let end = t.find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-').unwrap_or(t.len());
                let n = &t[..end];
                let digits = n.strip_prefix('-').unwrap_or(n);
                let (whole, part) = digits.split_once('.').map_or((digits, None), |(a, b)| (a, Some(b)));
                let good = |s: &str, most: usize| s.len() <= most && s.bytes().all(|b| b.is_ascii_digit());
                if !good(whole, 6) || !part.is_none_or(|p| good(p, 4)) || (part.is_some() && whole.is_empty()) {
                    return Err(Fit::No);
                }
                if end == t.len() {
                    return Err(Fit::Partly);
                }
                if whole.is_empty() || part.is_some_and(str::is_empty) {
                    return Err(Fit::No);
                }
                t = take(&t[end..], END)?;
                n.parse::<i64>().map(|i| json!(i)).or_else(|_| n.parse::<f64>().map(|f| json!(f))).map_err(|_| Fit::No)?
            }
            Kind::Text => match t.find(END) {
                Some(n) if n <= LONGEST => {
                    let v = &t[..n];
                    t = &t[n + END.len()..];
                    json!(v)
                }
                None if t.len() <= LONGEST + END.len() => return Err(Fit::Partly),
                _ => return Err(Fit::No),
            },
        };
        args.insert(next.0.into(), value);
    }
}

/// Whether the text after `<tool_call>` is a call, or can still become one.
pub fn fit(skills: &[Skill], t: &str) -> Fit {
    match read(skills, t) {
        Ok(_) => Fit::Whole,
        Err(f) => f,
    }
}

/// The skill and its settings, from a whole call.
pub fn call(skills: &[Skill], t: &str) -> Option<(String, Value)> {
    read(skills, t).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skills() -> Vec<Skill> {
        let tool = |name: &str, props: Value, required: Value| json!({ "type": "function", "function": { "name": name, "parameters": { "type": "object", "properties": props, "required": required } } });
        [
            tool("walk", json!({ "direction": { "type": "string", "enum": ["forward", "back"] }, "metres": { "type": "number" } }), json!(["direction", "metres"])),
            tool("walk_home", json!({}), json!([])),
            tool("remember", json!({ "note": { "type": "string" }, "loud": { "type": "boolean" } }), json!(["note"])),
        ]
        .iter()
        .map(|t| Skill::read(t).unwrap())
        .collect()
    }

    #[test]
    fn every_beginning_of_a_good_call_fits_and_only_the_end_is_whole() {
        let s = skills();
        for good in [
            "\n<function=walk>\n<parameter=metres>\n-0.5\n</parameter>\n<parameter=direction>\nback\n</parameter>\n</function>\n</tool_call>",
            "\n<function=walk_home>\n</function>\n</tool_call>",
            "\n<function=remember>\n<parameter=note>\nAsha <b>\nlikes आम\n</parameter>\n<parameter=loud>\ntrue\n</parameter>\n</function>\n</tool_call>",
        ] {
            for (n, _) in good.char_indices() {
                assert_eq!(fit(&s, &good[..n]), Fit::Partly, "{:?}", &good[..n]);
            }
            assert_eq!(fit(&s, good), Fit::Whole);
            assert_eq!(fit(&s, &format!("{good}x")), Fit::No);
        }
        let (name, args) = call(&s, "\n<function=walk>\n<parameter=direction>\nback\n</parameter>\n<parameter=metres>\n1\n</parameter>\n</function>\n</tool_call>").unwrap();
        assert_eq!((name.as_str(), args), ("walk", json!({ "direction": "back", "metres": 1 })));
    }

    #[test]
    fn what_no_skill_allows_does_not_fit() {
        let s = skills();
        for bad in [
            "\n<function=fly",
            "\n<function=walk>\n</function>",
            "\n<function=walk>\n<parameter=speed",
            "\n<function=walk>\n<parameter=direction>\nup",
            "\n<function=walk>\n<parameter=metres>\nfar",
            "\n<function=walk>\n<parameter=metres>\n1.\n",
            "\n<function=walk>\n<parameter=metres>\n1\n</parameter>\n<parameter=metres",
            "\n<function=walk>\n<parameter=metres>\n1\n</parameter>\n</function>",
            "{\"name\"",
        ] {
            assert_eq!(fit(&s, bad), Fit::No, "{bad:?}");
        }
    }
}
