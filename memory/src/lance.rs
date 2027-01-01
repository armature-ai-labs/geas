// SPDX-License-Identifier: Apache-2.0
//! A group as one Lance file. Only the file format is used (crate `lance-file`), not Lance's table engine.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array, LargeBinaryArray, RecordBatch, StringArray, UInt32Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::ConcreteFileVersion;
use lance_file::versions;
use lance_file::writer::FileWriterOptions;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_io::ReadBatchParams;
use object_store::path::Path as Inside;

use crate::files::{half, settle, Files};
use crate::{err, During, Error, Moment, Result, Whole};

pub(crate) struct Lance {
    run: tokio::runtime::Runtime,
    disk: Arc<ObjectStore>,
    scan: Arc<ScanScheduler>,
    none: LanceCache,
}

fn inside(at: &Path) -> Result<Inside> {
    let at = std::path::absolute(at).during("could not find the memory")?;
    Inside::from_absolute_path(&at).during("this folder's name cannot be used for a memory")
}

/// The columns. `vector` is only there when a moment of the group has one.
fn table(group: &[Whole], model: &str) -> Result<RecordBatch> {
    let m = |f: fn(&Moment) -> &str| -> ArrayRef { Arc::new(StringArray::from_iter_values(group.iter().map(|w| f(&w.moment)))) };
    let place = |i: usize| -> ArrayRef { Arc::new(Float64Array::from_iter(group.iter().map(|w| w.moment.place.map(|p| p[i])))) };
    let mut c: Vec<(&str, ArrayRef, bool)> = vec![
        ("id", Arc::new(Int64Array::from_iter_values(group.iter().map(|w| w.moment.id as i64))), false),
        ("time", Arc::new(Float64Array::from_iter_values(group.iter().map(|w| w.moment.time))), false),
        ("x", place(0), true),
        ("y", place(1), true),
        ("z", place(2), true),
        ("map", m(|m| &m.map), false),
        ("kind", m(|m| &m.kind), false),
        ("text", m(|m| &m.text), false),
        ("checked", Arc::new(BooleanArray::from_iter(group.iter().map(|w| Some(w.moment.checked)))), false),
        ("facts", Arc::new(StringArray::from_iter(group.iter().map(|w| (!w.moment.facts.is_null()).then(|| w.moment.facts.to_string())))), true),
        ("picture_bytes", Arc::new(Int64Array::from_iter_values(group.iter().map(|w| w.moment.picture_bytes as i64))), false),
        ("picture", Arc::new(LargeBinaryArray::from_iter(group.iter().map(|w| w.picture.as_deref()))), true),
    ];
    if let Some(n) = group.iter().find_map(|w| w.vector.as_ref().map(Vec::len)) {
        let mut all = Vec::with_capacity(n * group.len());
        for w in group {
            match &w.vector {
                Some(v) if v.len() == n => all.extend_from_slice(v),
                Some(_) => return err("vectors of different lengths in one memory"),
                None => all.resize(all.len() + n, 0.0),
            }
        }
        let has = NullBuffer::from_iter(group.iter().map(|w| w.vector.is_some()));
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        c.push(("vector", Arc::new(FixedSizeListArray::try_new(item, n as i32, Arc::new(Float32Array::from(all)), Some(has)).during("could not write the vectors")?), true));
    }
    let f: Vec<Field> = c.iter().map(|(n, a, null)| Field::new(*n, a.data_type().clone(), *null)).collect();
    let about = HashMap::from([("geas-memory".to_string(), "1".to_string()), ("vector-model".to_string(), model.to_string())]);
    RecordBatch::try_new(Arc::new(Schema::new_with_metadata(f, about)), c.into_iter().map(|c| c.1).collect()).during("could not write the moments")
}

fn said(at: &Path) -> String {
    format!("could not read {}", at.display())
}

impl Lance {
    pub(crate) fn new() -> Result<Lance> {
        let disk = Arc::new(ObjectStore::local());
        let run = tokio::runtime::Builder::new_current_thread().enable_all().build().during("could not start")?;
        let scan = run.block_on(async { ScanScheduler::new(disk.clone(), SchedulerConfig::max_bandwidth(&disk)) });
        Ok(Lance { run, disk, scan, none: LanceCache::with_capacity(0) })
    }
    fn save(&self, to: &Path, group: &[Whole], model: &str) -> Result<()> {
        let what = format!("could not write {}", to.display());
        let t = table(group, model)?;
        self.run.block_on(async {
            let s = lance_core::datatypes::Schema::try_from(t.schema().as_ref()).during(&what)?;
            let w = self.disk.create(&inside(to)?).await.during(&what)?;
            let mut w = versions::create_writer(ConcreteFileVersion::V2_2, w, s, FileWriterOptions::default()).during(&what)?;
            w.write_batch(&t).await.during(&what)?;
            w.finish().await.during(&what)?;
            Ok::<_, Error>(())
        })?;
        File::open(to).and_then(|f| f.sync_all()).during(&what)
    }
    fn load(&self, at: &Path, which: impl Fn(&str) -> bool, rows: ReadBatchParams) -> Result<Vec<RecordBatch>> {
        let what = said(at);
        self.run.block_on(async {
            let f = self.scan.open_file(&inside(at)?, &CachedFileSize::unknown()).await.during(&what)?;
            let r = FileReader::try_open(f, None, Arc::new(DecoderPlugins::default()), &self.none, FileReaderOptions::default()).await.during(&what)?;
            let names: Vec<String> = r.schema().fields.iter().map(|f| f.name.clone()).filter(|n| which(n)).collect();
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            let p = versions::reader_projection_from_column_names(r.version(), r.schema(), &names).during(&what)?;
            r.read_stream_projected(rows, 1024, 4, p, FilterExpression::no_filter()).await.during(&what)?.try_collect().await.during(&what)
        })
    }
}

fn whole(b: &RecordBatch) -> Option<Vec<Whole>> {
    let text = |n: &str| b.column_by_name(n).and_then(|c| c.as_string_opt::<i32>()).cloned();
    let num = |n: &str| b.column_by_name(n).and_then(|c| c.as_primitive_opt::<Float64Type>()).cloned();
    let id = b.column_by_name("id")?.as_primitive_opt::<Int64Type>()?;
    let (time, x, y, z) = (num("time")?, num("x")?, num("y")?, num("z")?);
    let (map, kind, line, facts) = (text("map")?, text("kind")?, text("text")?, text("facts")?);
    let bytes = b.column_by_name("picture_bytes")?.as_primitive_opt::<Int64Type>()?;
    let checked = b.column_by_name("checked")?.as_boolean_opt()?;
    let v = b.column_by_name("vector").and_then(|c| c.as_fixed_size_list_opt());
    (0..b.num_rows())
        .map(|i| {
            let vector = match v.filter(|v| v.is_valid(i)) {
                Some(v) => Some(v.value(i).as_primitive_opt::<Float32Type>()?.values().to_vec()),
                None => None,
            };
            let place = (x.is_valid(i) && y.is_valid(i) && z.is_valid(i)).then(|| [x.value(i), y.value(i), z.value(i)]);
            let facts = if facts.is_valid(i) { serde_json::from_str(facts.value(i)).ok()? } else { serde_json::Value::Null };
            let moment = Moment {
                id: id.value(i) as u64,
                time: time.value(i),
                place,
                map: map.value(i).into(),
                kind: kind.value(i).into(),
                text: line.value(i).into(),
                checked: checked.value(i),
                facts,
                picture_bytes: bytes.value(i) as u64,
            };
            Some(Whole { moment, vector, picture: None })
        })
        .collect()
}

impl Files for Lance {
    fn ending(&self) -> &'static str {
        "lance"
    }
    fn write(&self, at: &Path, group: &[Whole], model: &str) -> Result<()> {
        let h = half(at);
        self.save(&h, group, model)?;
        fs::rename(&h, at).during("could not store the moments")?;
        settle(at.parent().unwrap_or(Path::new(".")))
    }
    fn index(&self, at: &Path) -> Result<Vec<Whole>> {
        let mut all = Vec::new();
        for b in self.load(at, |n| n != "picture", ReadBatchParams::RangeFull)? {
            all.extend(whole(&b).ok_or_else(|| Error(format!("{}: not a file of this memory", said(at))))?);
        }
        Ok(all)
    }
    fn picture(&self, at: &Path, row: usize, _: u64) -> Result<Option<Vec<u8>>> {
        let b = self.load(at, |n| n == "picture", ReadBatchParams::Indices(UInt32Array::from(vec![row as u32])))?;
        let c = b.first().and_then(|b| b.column(0).as_binary_opt::<i64>()).filter(|c| c.len() == 1).ok_or_else(|| Error(said(at)))?;
        Ok(c.is_valid(0).then(|| c.value(0).to_vec()))
    }
    fn replace(&self, at: &Path, keep: &[Whole], model: &str) -> Result<()> {
        self.write(at, keep, model)
    }
    fn remove(&self, at: &Path) -> Result<()> {
        fs::remove_file(at).during("could not delete forgotten moments")?;
        settle(at.parent().unwrap_or(Path::new(".")))
    }
}
