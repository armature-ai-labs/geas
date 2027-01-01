"""Writes crates/geas-llm/src/unicode.rs: which characters are letters (L*) and marks (M*)."""
import sys, unicodedata
def ranges(first):
    out, start = [], None
    for c in range(0x110000):
        yes = unicodedata.category(chr(c))[0] == first
        if yes and start is None: start = c
        if not yes and start is not None: out.append((start, c - 1)); start = None
    return out
L, M = ranges("L"), ranges("M")
def table(name, r):
    s, line = f"static {name}: [(u32, u32); {len(r)}] = [\n", "   "
    for a, b in r:
        x = f" (0x{a:x}, 0x{b:x}),"
        if len(line) + len(x) > 150: s += line + "\n"; line = "   "
        line += x
    return s + line + "\n];\n"
print(f'''// SPDX-License-Identifier: Apache-2.0
//! Letters and marks by Unicode {unicodedata.unidata_version}. Made by crates/geas-llm/gen_unicode.py; do not edit.

fn within(table: &[(u32, u32)], c: char) -> bool {{
    let c = c as u32;
    table.binary_search_by(|(a, b)| if c < *a {{ std::cmp::Ordering::Greater }} else if c > *b {{ std::cmp::Ordering::Less }} else {{ std::cmp::Ordering::Equal }}).is_ok()
}}

/// \\\\p{{L}}
pub fn is_letter(c: char) -> bool {{
    if c.is_ascii() {{ c.is_ascii_alphabetic() }} else {{ within(&LETTERS, c) }}
}}

/// \\\\p{{M}}
pub fn is_mark(c: char) -> bool {{
    !c.is_ascii() && within(&MARKS, c)
}}

'''.replace("\\\\p", "\\p") + table("LETTERS", L) + "\n" + table("MARKS", M), end="")
