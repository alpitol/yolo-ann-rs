//! Annotation data model plus YOLO / COCO (de)serialization.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use serde::{Deserialize, Serialize};

/// Class list with explicit label ids, one `<id> <name>` per line.
pub const METADATA_FILE: &str = "metadata.txt";

pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "bmp", "webp"];

/// Bounding box in normalized image coordinates (0..1), corners.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub class: usize,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    /// COCO annotation id from an import or an earlier export, kept through edits
    /// so that a COCO export doesn't renumber annotations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<i64>,
}

impl BBox {
    pub fn normalized(mut self) -> Self {
        if self.x0 > self.x1 {
            std::mem::swap(&mut self.x0, &mut self.x1);
        }
        if self.y0 > self.y1 {
            std::mem::swap(&mut self.y0, &mut self.y1);
        }
        self
    }

    pub fn clamped(self) -> Self {
        let b = self.normalized();
        BBox {
            x0: b.x0.clamp(0.0, 1.0),
            y0: b.y0.clamp(0.0, 1.0),
            x1: b.x1.clamp(0.0, 1.0),
            y1: b.y1.clamp(0.0, 1.0),
            ..b
        }
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }

    pub fn area(&self) -> f64 {
        (self.x1 - self.x0).abs() * (self.y1 - self.y0).abs()
    }

    /// Pixel rect (x, y, w, h).
    pub fn to_pixels(self, w: u32, h: u32) -> (f64, f64, f64, f64) {
        let (w, h) = (w as f64, h as f64);
        (
            self.x0 * w,
            self.y0 * h,
            (self.x1 - self.x0) * w,
            (self.y1 - self.y0) * h,
        )
    }
}

/// Annotations of a single image held in memory.
#[derive(Clone, Debug, Default)]
pub struct ImageAnn {
    pub boxes: Vec<BBox>,
    /// Not yet written to the YOLO labels folder.
    pub dirty: bool,
    /// Boxes as of the last import or export (YOLO or COCO). Differing boxes are
    /// real edits that would be lost on quit.
    pub exported: Vec<BBox>,
    pub undo: Vec<Vec<BBox>>,
    pub redo: Vec<Vec<BBox>>,
}

impl ImageAnn {
    pub fn clean(boxes: Vec<BBox>) -> Self {
        ImageAnn {
            exported: boxes.clone(),
            boxes,
            ..Default::default()
        }
    }

    pub fn modified(&self) -> bool {
        self.boxes != self.exported
    }

    pub fn mark_exported(&mut self) {
        self.exported = self.boxes.clone();
    }

    /// Call before every mutation.
    pub fn snapshot(&mut self) {
        self.undo.push(self.boxes.clone());
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.dirty = true;
    }

    /// Change the class index of every box, including undo/redo history and the
    /// last exported state, so `modified()` and undo stay consistent.
    pub fn remap_classes(&mut self, f: impl Fn(usize) -> usize) {
        let lists = std::iter::once(&mut self.boxes)
            .chain(std::iter::once(&mut self.exported))
            .chain(self.undo.iter_mut())
            .chain(self.redo.iter_mut());
        for b in lists.flatten() {
            b.class = f(b.class);
        }
    }

    pub fn undo(&mut self) -> bool {
        match self.undo.pop() {
            Some(prev) => {
                self.redo.push(std::mem::replace(&mut self.boxes, prev));
                self.dirty = true;
                true
            }
            None => false,
        }
    }

    pub fn redo(&mut self) -> bool {
        match self.redo.pop() {
            Some(next) => {
                self.undo.push(std::mem::replace(&mut self.boxes, next));
                self.dirty = true;
                true
            }
            None => false,
        }
    }
}

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Lists image file names of a directory (non-recursive), naturally sorted.
pub fn scan_images(dir: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| !t.is_dir()).unwrap_or(false))
        .filter(|e| is_image(&e.path()))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort_by(|a, b| natural_cmp(a, b));
    Ok(names)
}

/// "img2" < "img10".
pub fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    natural_cmp_ci(a.as_bytes(), b.as_bytes()).then_with(|| a.cmp(b))
}

fn natural_cmp_ci(mut a: &[u8], mut b: &[u8]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    loop {
        match (a.first(), b.first()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(ca), Some(cb)) if ca.is_ascii_digit() && cb.is_ascii_digit() => {
                let la = a.iter().take_while(|c| c.is_ascii_digit()).count();
                let lb = b.iter().take_while(|c| c.is_ascii_digit()).count();
                let (na, nb) = (&a[..la], &b[..lb]);
                let ta = trim_zeros(na);
                let tb = trim_zeros(nb);
                let ord = ta
                    .len()
                    .cmp(&tb.len())
                    .then_with(|| ta.cmp(tb))
                    .then_with(|| la.cmp(&lb));
                if ord != Ordering::Equal {
                    return ord;
                }
                a = &a[la..];
                b = &b[lb..];
            }
            (Some(ca), Some(cb)) => {
                let ord = ca.to_ascii_lowercase().cmp(&cb.to_ascii_lowercase());
                if ord != Ordering::Equal {
                    return ord;
                }
                a = &a[1..];
                b = &b[1..];
            }
        }
    }
}

fn trim_zeros(s: &[u8]) -> &[u8] {
    let n = s.iter().take_while(|c| **c == b'0').count();
    &s[n..]
}

pub fn label_path(labels_dir: &Path, image_name: &str) -> PathBuf {
    let stem = Path::new(image_name)
        .file_stem()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    let mut p = labels_dir.join(stem);
    p.set_extension("txt");
    p
}

/// The YOLO (Ultralytics) layout: the labels of `ds/images/train` live in
/// `ds/labels/train` (last `images` component replaced by `labels`), if it exists.
pub fn sibling_labels_dir(images_dir: &Path) -> Option<PathBuf> {
    let comps: Vec<_> = images_dir.components().map(|c| c.as_os_str()).collect();
    let i = comps.iter().rposition(|c| *c == "images")?;
    let p: PathBuf = comps
        .iter()
        .enumerate()
        .map(|(j, c)| {
            if j == i {
                std::ffi::OsStr::new("labels")
            } else {
                c
            }
        })
        .collect();
    p.is_dir().then_some(p)
}

/// Reads `<stem>.txt` for every image that has one in `dir`.
/// Returns image name -> boxes, and the number of unreadable files.
pub fn read_yolo_dir(
    dir: &Path,
    images: &[String],
    ids: &ClassIds,
) -> Result<(HashMap<String, Vec<BBox>>, usize)> {
    let present: std::collections::HashSet<std::ffi::OsString> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .flatten()
        .map(|e| e.file_name())
        .collect();
    let mut out = HashMap::new();
    let mut errors = 0;
    for name in images {
        let p = label_path(dir, name);
        if !p.file_name().is_some_and(|f| present.contains(f)) {
            continue;
        }
        match std::fs::read_to_string(&p) {
            Ok(t) => {
                out.insert(name.clone(), parse_yolo(&t, ids));
            }
            Err(_) => errors += 1,
        }
    }
    Ok((out, errors))
}

/// Class ids as written in label files, for class files that give explicit ids
/// (`<id> <name>` lines, e.g. `metadata.txt`). `ids[i]` is the file id of class
/// index `i`; empty means the file id is the class index (plain YOLO).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ClassIds(pub Vec<usize>);

impl ClassIds {
    pub fn is_identity(&self) -> bool {
        self.0.is_empty()
    }

    /// File id -> class index. Ids missing from the class file map past the
    /// class list (`len + id`), so they survive a save unchanged.
    pub fn to_index(&self, id: usize) -> usize {
        if self.is_identity() {
            return id;
        }
        self.0
            .iter()
            .position(|&i| i == id)
            .unwrap_or(self.0.len() + id)
    }

    pub fn to_id(&self, class: usize) -> usize {
        match self.0.get(class) {
            Some(&id) => id,
            None if self.is_identity() => class,
            None => class.saturating_sub(self.0.len()),
        }
    }
}

pub fn parse_yolo(text: &str, ids: &ClassIds) -> Vec<BBox> {
    text.lines()
        .filter_map(|line| {
            let mut it = line.split_whitespace();
            let id: usize = it.next()?.parse::<f64>().ok().map(|c| c as usize)?;
            let class = ids.to_index(id);
            let v: Vec<f64> = it.take(4).filter_map(|s| s.parse().ok()).collect();
            if v.len() != 4 {
                return None;
            }
            let (cx, cy, w, h) = (v[0], v[1], v[2], v[3]);
            Some(BBox {
                class,
                x0: cx - w / 2.0,
                y0: cy - h / 2.0,
                x1: cx + w / 2.0,
                y1: cy + h / 2.0,
                id: None,
            })
        })
        .collect()
}

pub fn format_yolo(boxes: &[BBox], ids: &ClassIds) -> String {
    let mut s = String::new();
    for b in boxes {
        let b = b.normalized();
        s.push_str(&format!(
            "{} {:.6} {:.6} {:.6} {:.6}\n",
            ids.to_id(b.class),
            (b.x0 + b.x1) / 2.0,
            (b.y0 + b.y1) / 2.0,
            b.x1 - b.x0,
            b.y1 - b.y0
        ));
    }
    s
}

/// Write via temp file + rename so a crash never leaves a half-written file.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

/// Class names and their label file ids. Formats: one name per line, `<id> <name>`
/// per line (e.g. `metadata.txt`), or a `data.yaml`.
pub fn read_classes(path: &Path) -> Result<(Vec<String>, ClassIds)> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml") {
        let names =
            parse_data_yaml(&text).with_context(|| format!("parsing {}", path.display()))?;
        return Ok((names, ClassIds::default()));
    }
    if let Some(v) = parse_id_names(&text) {
        return Ok(v);
    }
    Ok((
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect(),
        ClassIds::default(),
    ))
}

/// `<id> <name>` on every non-empty line, with distinct ids. `None` if the text
/// is not in that format. Ids `0, 1, 2, ...` in order give an identity mapping.
pub fn parse_id_names(text: &str) -> Option<(Vec<String>, ClassIds)> {
    let mut names = Vec::new();
    let mut ids = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let (id, name) = line.split_once(char::is_whitespace)?;
        let id: usize = id.parse().ok()?;
        let name = name.trim();
        if name.is_empty() || ids.contains(&id) {
            return None;
        }
        ids.push(id);
        names.push(name.to_string());
    }
    if names.is_empty() {
        return None;
    }
    if ids.iter().enumerate().all(|(i, &id)| i == id) {
        ids.clear();
    }
    Some((names, ClassIds(ids)))
}

/// Inverse of [`parse_id_names`].
pub fn format_id_names(names: &[String], ids: &ClassIds) -> String {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| format!("{} {n}\n", ids.to_id(i)))
        .collect()
}

/// Class names from an Ultralytics-style `data.yaml`: `names` is either a list
/// or a `{index: name}` map.
pub fn parse_data_yaml(text: &str) -> Result<Vec<String>> {
    use serde_yaml_ng::Value;
    let doc: Value = serde_yaml_ng::from_str(text)?;
    let names = doc.get("names").context("no `names` in yaml")?;
    let classes: Vec<String> = match names {
        Value::Sequence(seq) => seq.iter().map(yaml_scalar).collect::<Result<_>>()?,
        Value::Mapping(map) => {
            let mut by_idx = std::collections::BTreeMap::new();
            for (k, v) in map {
                let i = match k {
                    Value::Number(n) => n.as_u64(),
                    Value::String(s) => s.trim().parse().ok(),
                    _ => None,
                }
                .with_context(|| format!("class index {k:?} is not a number"))?;
                by_idx.insert(i as usize, yaml_scalar(v)?);
            }
            let n = by_idx.keys().next_back().map_or(0, |&i| i + 1);
            (0..n)
                .map(|i| by_idx.remove(&i).unwrap_or_else(|| format!("class{i}")))
                .collect()
        }
        _ => anyhow::bail!("`names` must be a list or a map"),
    };
    if let Some(nc) = doc.get("nc").and_then(Value::as_u64)
        && nc as usize != classes.len()
    {
        anyhow::bail!("nc is {nc} but {} names are given", classes.len());
    }
    Ok(classes)
}

fn yaml_scalar(v: &serde_yaml_ng::Value) -> Result<String> {
    use serde_yaml_ng::Value;
    Ok(match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => anyhow::bail!("class name {v:?} is not a string"),
    })
}

/// Look for a classes file (classes.txt, obj.names, metadata.txt, *.names, data.yaml)
/// in `dir`, or in its parent if `dir` is an `images` or `labels` folder.
pub fn find_classes_file(dir: &Path) -> Option<PathBuf> {
    find_classes_file_in(dir).or_else(|| {
        let name = dir.file_name()?.to_str()?;
        if name == "images" || name == "labels" {
            find_classes_file_in(dir.parent()?)
        } else {
            None
        }
    })
}

fn find_classes_file_in(dir: &Path) -> Option<PathBuf> {
    for name in ["classes.txt", "obj.names", "classes.names"] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let meta = dir.join(METADATA_FILE);
    if std::fs::read_to_string(&meta).is_ok_and(|t| parse_id_names(&t).is_some()) {
        return Some(meta);
    }
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("names"))
        .or_else(|| {
            ["data.yaml", "dataset.yaml"]
                .iter()
                .map(|n| dir.join(n))
                .find(|p| p.is_file())
        })
}

/// Category id and supercategory of a class as read from a COCO file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CocoCategory {
    pub id: i64,
    #[serde(default)]
    pub supercategory: String,
}

/// COCO categories per class index, kept from an import so that an export
/// writes the same category ids. Empty means standard COCO: id = index + 1.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CocoCategories(pub Vec<CocoCategory>);

impl CocoCategories {
    /// Classes past the list get ids continuing after the largest known id.
    pub fn id(&self, class: usize) -> i64 {
        match self.0.get(class) {
            Some(c) => c.id,
            None => {
                let next = self.0.iter().map(|c| c.id + 1).max().unwrap_or(1);
                next + (class - self.0.len()) as i64
            }
        }
    }

    pub fn supercategory(&self, class: usize) -> &str {
        self.0.get(class).map_or("", |c| c.supercategory.as_str())
    }
}

pub type JsonMap = serde_json::Map<String, serde_json::Value>;

/// Fields of COCO images and annotations that yolo-ann doesn't use (e.g.
/// `attributes`), kept from an import and written back unchanged on export.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CocoExtra {
    /// Top-level fields other than `images`, `annotations` and `categories`
    /// (e.g. `info`).
    #[serde(default)]
    pub top: JsonMap,
    /// By image file name.
    #[serde(default)]
    pub images: std::collections::BTreeMap<String, JsonMap>,
    /// By annotation id.
    #[serde(default)]
    pub annotations: std::collections::BTreeMap<i64, JsonMap>,
}

const COCO_IMAGE_KEYS: &[&str] = &["id", "file_name", "width", "height"];
/// `segmentation` is dropped: it would no longer match an edited box.
const COCO_ANN_KEYS: &[&str] = &[
    "id",
    "image_id",
    "category_id",
    "bbox",
    "area",
    "iscrowd",
    "segmentation",
];

fn extra_fields(v: &serde_json::Value, known: &[&str]) -> Option<JsonMap> {
    let m: JsonMap = v
        .as_object()?
        .iter()
        .filter(|(k, _)| !known.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    (!m.is_empty()).then_some(m)
}

/// Appends `extra` fields that `obj` doesn't already have.
fn add_extra(obj: &mut serde_json::Value, extra: Option<&JsonMap>) {
    if let (Some(o), Some(extra)) = (obj.as_object_mut(), extra) {
        for (k, v) in extra {
            o.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
}

pub struct CocoImport {
    /// image file name -> boxes
    pub images: HashMap<String, Vec<BBox>>,
    /// image file name -> COCO image id
    pub image_ids: HashMap<String, i64>,
    pub extra: CocoExtra,
    /// Classes from categories (sorted by id); box classes index into this.
    pub categories: Vec<String>,
    /// Original id and supercategory of each class in `categories`.
    pub coco_categories: CocoCategories,
    pub skipped_unknown_class: usize,
    pub skipped_unknown_image: usize,
}

/// Parses COCO json. The categories, sorted by id, become the class list.
pub fn import_coco(
    path: &Path,
    image_dir: &Path,
    known_images: &std::collections::HashSet<&str>,
) -> Result<CocoImport> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&text).context("parsing COCO json")?;

    let mut cats: Vec<(i64, String, String)> = json["categories"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|c| {
                    Some((
                        c["id"].as_i64()?,
                        c["name"].as_str()?.to_string(),
                        c["supercategory"].as_str().unwrap_or("").to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    cats.sort();
    let categories: Vec<String> = cats.iter().map(|(_, n, _)| n.clone()).collect();
    let coco_categories = CocoCategories(
        cats.iter()
            .map(|(id, _, s)| CocoCategory {
                id: *id,
                supercategory: s.clone(),
            })
            .collect(),
    );
    let cat_to_class: HashMap<i64, usize> = cats
        .iter()
        .enumerate()
        .map(|(i, (id, _, _))| (*id, i))
        .collect();

    struct Img {
        name: String,
        w: f64,
        h: f64,
    }
    let mut images: HashMap<i64, Img> = HashMap::new();
    let mut out: HashMap<String, Vec<BBox>> = HashMap::new();
    let mut image_ids: HashMap<String, i64> = HashMap::new();
    let mut extra = CocoExtra {
        top: extra_fields(&json, &["images", "annotations", "categories"]).unwrap_or_default(),
        ..Default::default()
    };
    let mut skipped_unknown_image = 0;
    for im in json["images"].as_array().into_iter().flatten() {
        let (Some(id), Some(name)) = (im["id"].as_i64(), im["file_name"].as_str()) else {
            continue;
        };
        let name = Path::new(name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name)
            .to_string();
        if !known_images.contains(name.as_str()) {
            skipped_unknown_image += 1;
            continue;
        }
        let (mut w, mut h) = (
            im["width"].as_f64().unwrap_or(0.0),
            im["height"].as_f64().unwrap_or(0.0),
        );
        if (w <= 0.0 || h <= 0.0)
            && let Ok(sz) = imagesize::size(image_dir.join(&name))
        {
            (w, h) = (sz.width as f64, sz.height as f64);
        }
        out.insert(name.clone(), Vec::new());
        image_ids.insert(name.clone(), id);
        if let Some(e) = extra_fields(im, COCO_IMAGE_KEYS) {
            extra.images.insert(name.clone(), e);
        }
        images.insert(id, Img { name, w, h });
    }

    let mut skipped_unknown_class = 0;
    for a in json["annotations"].as_array().into_iter().flatten() {
        let Some(img) = a["image_id"].as_i64().and_then(|id| images.get(&id)) else {
            continue;
        };
        let Some(class) = a["category_id"].as_i64().and_then(|c| cat_to_class.get(&c)) else {
            skipped_unknown_class += 1;
            continue;
        };
        let Some(bb) = a["bbox"].as_array() else {
            continue;
        };
        let v: Vec<f64> = bb.iter().filter_map(|x| x.as_f64()).collect();
        if v.len() != 4 || img.w <= 0.0 || img.h <= 0.0 {
            continue;
        }
        let id = a["id"].as_i64();
        if let Some(id) = id
            && let Some(e) = extra_fields(a, COCO_ANN_KEYS)
        {
            extra.annotations.insert(id, e);
        }
        out.get_mut(&img.name).unwrap().push(BBox {
            class: *class,
            x0: v[0] / img.w,
            y0: v[1] / img.h,
            x1: (v[0] + v[2]) / img.w,
            y1: (v[1] + v[3]) / img.h,
            id,
        });
    }
    Ok(CocoImport {
        images: out,
        image_ids,
        extra,
        categories,
        coco_categories,
        skipped_unknown_class,
        skipped_unknown_image,
    })
}

/// An image to export to COCO. `id` and the box ids are kept when set.
pub struct CocoImage {
    pub name: String,
    pub id: Option<i64>,
    pub width: u32,
    pub height: u32,
    pub boxes: Vec<BBox>,
}

/// Keeps set, unique ids. Missing and duplicate ones get new ids past the largest
/// one and at least `min_new`.
pub fn fill_ids<'a>(ids: impl IntoIterator<Item = &'a mut Option<i64>>, min_new: i64) {
    let ids: Vec<&mut Option<i64>> = ids.into_iter().collect();
    let mut next = ids
        .iter()
        .filter_map(|i| **i)
        .map(|i| i + 1)
        .max()
        .unwrap_or(1)
        .max(min_new);
    let mut seen = std::collections::HashSet::new();
    for id in ids {
        if !id.is_some_and(|v| seen.insert(v)) {
            *id = Some(next);
            next += 1;
        }
    }
}

/// COCO detection json. Category ids and supercategories come from `cats`
/// (standard id = class index + 1 when empty), pixel coordinates rounded to 0.01.
/// Image and annotation ids are kept; missing ones are filled in `images` (see
/// [`fill_ids`]), new image ids being at least `min_new_image_id`. Fields in
/// `extra` are appended to the matching images and annotations.
pub fn export_coco(
    classes: &[String],
    cats: &CocoCategories,
    images: &mut [CocoImage],
    min_new_image_id: i64,
    extra: &CocoExtra,
) -> serde_json::Value {
    use serde_json::json;
    fill_ids(images.iter_mut().map(|i| &mut i.id), min_new_image_id);
    fill_ids(
        images
            .iter_mut()
            .flat_map(|i| i.boxes.iter_mut().map(|b| &mut b.id)),
        1,
    );
    let r2 = |v: f64| (v * 100.0).round() / 100.0;
    let categories: Vec<_> = classes
        .iter()
        .enumerate()
        .map(|(i, n)| json!({"id": cats.id(i), "name": n, "supercategory": cats.supercategory(i)}))
        .collect();
    let mut imgs = Vec::new();
    let mut anns = Vec::new();
    for im in images.iter() {
        let (w, h) = (im.width, im.height);
        let mut img = json!({"id": im.id, "file_name": im.name, "width": w, "height": h});
        add_extra(&mut img, extra.images.get(&im.name));
        imgs.push(img);
        for b in &im.boxes {
            let (x, y, bw, bh) = b.normalized().to_pixels(w, h);
            let (x, y, bw, bh) = (r2(x), r2(y), r2(bw), r2(bh));
            let mut ann = json!({
                "id": b.id,
                "image_id": im.id,
                "category_id": cats.id(b.class),
                "bbox": [x, y, bw, bh],
                "area": r2(bw * bh),
                "iscrowd": 0,
            });
            add_extra(&mut ann, b.id.and_then(|id| extra.annotations.get(&id)));
            anns.push(ann);
        }
    }
    let mut out = json!({
        "info": {"description": format!("yolo-ann {}", env!("CARGO_PKG_VERSION"))},
        "licenses": [],
    });
    if let Some(o) = out.as_object_mut() {
        o.extend(extra.top.clone());
        o.insert("categories".into(), categories.into());
        o.insert("images".into(), imgs.into());
        o.insert("annotations".into(), anns.into());
    }
    out
}

/// Readable json for a COCO file: top-level keys on their own lines and one
/// compact array element (image, annotation, ...) per line.
pub fn coco_to_string(v: &serde_json::Value) -> String {
    let Some(obj) = v.as_object() else {
        return v.to_string();
    };
    let mut out = String::from("{\n");
    for (i, (k, val)) in obj.iter().enumerate() {
        out.push_str(&format!("  {}: ", serde_json::Value::from(k.as_str())));
        match val.as_array() {
            Some(arr) if !arr.is_empty() => {
                out.push_str("[\n");
                for (j, e) in arr.iter().enumerate() {
                    let sep = if j + 1 < arr.len() { "," } else { "" };
                    out.push_str(&format!("    {e}{sep}\n"));
                }
                out.push_str("  ]");
            }
            _ => out.push_str(&val.to_string()),
        }
        out.push_str(if i + 1 < obj.len() { ",\n" } else { "\n" });
    }
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yolo_roundtrip() {
        let b = vec![BBox {
            class: 2,
            x0: 0.1,
            y0: 0.2,
            x1: 0.5,
            y1: 0.6,
            id: None,
        }];
        let ids = ClassIds::default();
        let back = parse_yolo(&format_yolo(&b, &ids), &ids);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].class, 2);
        assert!((back[0].x0 - 0.1).abs() < 1e-6 && (back[0].y1 - 0.6).abs() < 1e-6);
    }

    #[test]
    fn yolo_ignores_garbage_and_extra_columns() {
        let v = parse_yolo(
            "0 0.5 0.5 0.2 0.2 0.93\n\nfoo\n1 0.1 0.1\n",
            &ClassIds::default(),
        );
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn natural_sort() {
        let mut v = vec!["img10.jpg", "img2.jpg", "img1.jpg", "Img3.jpg"];
        v.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(v, vec!["img1.jpg", "img2.jpg", "Img3.jpg", "img10.jpg"]);
    }

    #[test]
    fn coco_roundtrip() {
        let classes = vec!["a".to_string(), "b".to_string()];
        let b = BBox {
            class: 1,
            x0: 0.25,
            y0: 0.5,
            x1: 0.5,
            y1: 1.0,
            id: None,
        };
        let json = export_coco(
            &classes,
            &CocoCategories::default(),
            &mut [CocoImage {
                name: "x.jpg".into(),
                id: None,
                width: 400,
                height: 200,
                boxes: vec![b],
            }],
            1,
            &CocoExtra::default(),
        );
        let dir = std::env::temp_dir().join(format!("yolo_ann_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.json");
        let text = coco_to_string(&json);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            json
        );
        assert!(text.starts_with("{\n  \"info\": "));
        assert!(text.contains(
            "\n    {\"id\":1,\"image_id\":1,\"category_id\":2,\"bbox\":[100.0,100.0,100.0,100.0],\"area\":10000.0,\"iscrowd\":0}\n"
        ));
        std::fs::write(&p, text).unwrap();
        let known: std::collections::HashSet<&str> = ["x.jpg"].into_iter().collect();
        let imp = import_coco(&p, &dir, &known).unwrap();
        assert_eq!(imp.categories, classes);
        assert_eq!(imp.coco_categories.id(0), 1);
        let got = &imp.images["x.jpg"][0];
        assert_eq!(got.class, 1);
        assert!((got.x0 - 0.25).abs() < 1e-9 && (got.y1 - 1.0).abs() < 1e-9);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn coco_keeps_category_image_and_annotation_ids() {
        let dir = std::env::temp_dir().join(format!("yolo_ann_test_ids_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.json");
        std::fs::write(
            &p,
            r#"{"categories": [{"id": 1, "name": "b", "supercategory": "vessel"},
                               {"id": 0, "name": "a", "supercategory": "vessel"}],
                "images": [{"id": 7, "file_name": "x.jpg", "width": 100, "height": 100}],
                "annotations": [{"id": 10, "image_id": 7, "category_id": 0, "bbox": [10, 10, 20, 20]},
                                {"id": 5, "image_id": 7, "category_id": 1, "bbox": [10, 10, 20, 20]}]}"#,
        )
        .unwrap();
        let known: std::collections::HashSet<&str> = ["x.jpg"].into_iter().collect();
        let imp = import_coco(&p, &dir, &known).unwrap();
        assert_eq!(imp.categories, ["a", "b"]);
        assert_eq!(imp.image_ids["x.jpg"], 7);
        let mut boxes = imp.images["x.jpg"].clone();
        assert_eq!(
            boxes.iter().map(|b| b.id).collect::<Vec<_>>(),
            [Some(10), Some(5)]
        );
        // A copy of a box (duplicate id) and a new box both get fresh ids.
        boxes.push(BBox {
            class: 3,
            ..boxes[0]
        });
        boxes.push(BBox {
            id: None,
            ..boxes[1]
        });
        let mut images = [
            CocoImage {
                name: "new.jpg".into(),
                id: None,
                width: 100,
                height: 100,
                boxes: vec![BBox {
                    id: None,
                    ..boxes[0]
                }],
            },
            CocoImage {
                name: "x.jpg".into(),
                id: Some(7),
                width: 100,
                height: 100,
                boxes,
            },
        ];
        let json = export_coco(
            &imp.categories,
            &imp.coco_categories,
            &mut images,
            1,
            &imp.extra,
        );
        assert_eq!(
            json["categories"],
            serde_json::json!([
                {"id": 0, "name": "a", "supercategory": "vessel"},
                {"id": 1, "name": "b", "supercategory": "vessel"},
            ])
        );
        let field = |arr: &str, k: &str| -> Vec<i64> {
            json[arr]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a[k].as_i64().unwrap())
                .collect()
        };
        assert_eq!(field("annotations", "category_id"), [0, 0, 1, 3, 1]);
        assert_eq!(field("images", "id"), [8, 7]);
        assert_eq!(field("annotations", "image_id"), [8, 7, 7, 7, 7]);
        assert_eq!(field("annotations", "id"), [11, 10, 5, 12, 13]);
        // Filled ids are written back so the next export gives the same ids.
        assert_eq!(images[0].id, Some(8));
        assert_eq!(images[1].boxes[2].id, Some(12));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn coco_keeps_unused_fields() {
        let dir = std::env::temp_dir().join(format!("yolo_ann_test_extra_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.json");
        std::fs::write(
            &p,
            r#"{"info": {"description": "ground truth"},
                "categories": [{"id": 0, "name": "a"}],
                "images": [{"id": 7, "file_name": "x.jpg", "width": 100, "height": 100, "license": 2}],
                "annotations": [{"id": 10, "image_id": 7, "category_id": 0, "bbox": [10, 10, 20, 20],
                                 "area": 400, "iscrowd": 0, "segmentation": [[1, 2, 3, 4]],
                                 "attributes": {"source": "human_audit"}},
                                {"id": 5, "image_id": 7, "category_id": 0, "bbox": [10, 10, 20, 20]}]}"#,
        )
        .unwrap();
        let known: std::collections::HashSet<&str> = ["x.jpg"].into_iter().collect();
        let imp = import_coco(&p, &dir, &known).unwrap();
        let mut boxes = imp.images["x.jpg"].clone();
        boxes[0].x1 = 0.5;
        // A copy of the box with attributes gets a new id and no attributes.
        boxes.push(boxes[0]);
        let json = export_coco(
            &imp.categories,
            &imp.coco_categories,
            &mut [CocoImage {
                name: "x.jpg".into(),
                id: Some(7),
                width: 100,
                height: 100,
                boxes,
            }],
            1,
            &imp.extra,
        );
        use serde_json::json;
        assert_eq!(json["info"], json!({"description": "ground truth"}));
        assert_eq!(
            json["images"][0],
            json!({"id": 7, "file_name": "x.jpg", "width": 100, "height": 100, "license": 2})
        );
        let anns = json["annotations"].as_array().unwrap();
        assert_eq!(
            anns[0],
            json!({"id": 10, "image_id": 7, "category_id": 0, "bbox": [10.0, 10.0, 40.0, 20.0],
                   "area": 800.0, "iscrowd": 0, "attributes": {"source": "human_audit"}})
        );
        assert!(anns[1].get("attributes").is_none());
        assert_eq!(anns[2]["id"], 11);
        assert!(anns[2].get("attributes").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fill_ids_keeps_unique_ids() {
        let mut ids = [None, Some(4), Some(2), Some(4), None];
        fill_ids(ids.iter_mut(), 1);
        assert_eq!(ids, [Some(5), Some(4), Some(2), Some(6), Some(7)]);
        let mut ids = [None, Some(2)];
        fill_ids(ids.iter_mut(), 10);
        assert_eq!(ids, [Some(10), Some(2)]);
    }

    #[test]
    fn id_name_classes() {
        let meta = "1 motor_boat\n2 sailing_boat\n3 ship\n\n5 floating object\n";
        let (names, ids) = parse_id_names(meta).unwrap();
        assert_eq!(
            names,
            ["motor_boat", "sailing_boat", "ship", "floating object"]
        );
        assert_eq!(ids.0, [1, 2, 3, 5]);
        assert_eq!(format_id_names(&names, &ids), meta.replace("\n\n", "\n"));

        let boxes = parse_yolo(
            "1 0.5 0.5 0.2 0.2\n5 0.5 0.5 0.2 0.2\n7 0.5 0.5 0.2 0.2\n",
            &ids,
        );
        assert_eq!(
            boxes.iter().map(|b| b.class).collect::<Vec<_>>(),
            [0, 3, 11]
        );
        let back = format_yolo(&boxes, &ids);
        let back_ids: Vec<_> = back.lines().map(|l| l.split(' ').next().unwrap()).collect();
        assert_eq!(
            back_ids,
            ["1", "5", "7"],
            "unknown ids survive a round trip"
        );

        assert!(parse_id_names("0 a\n1 b\n").unwrap().1.is_identity());
        assert!(parse_id_names("ship\nboat\n").is_none());
        assert!(parse_id_names("1 a\n1 b\n").is_none(), "duplicate ids");
        assert!(parse_id_names("1\n").is_none());
        assert!(parse_id_names("").is_none());
    }

    #[test]
    fn finds_metadata_in_dataset_root() {
        let root = std::env::temp_dir().join(format!("yolo_ann_meta_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("images")).unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        std::fs::write(root.join("metadata.txt"), "1 boat\n").unwrap();
        assert_eq!(
            find_classes_file(&root.join("images")),
            Some(root.join("metadata.txt"))
        );
        assert_eq!(find_classes_file(&root.join("other")), None);
        std::fs::write(root.join("other/metadata.txt"), "not classes\n").unwrap();
        assert_eq!(find_classes_file(&root.join("other")), None);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn sibling_labels() {
        let root = std::env::temp_dir().join(format!("yolo_ann_sib_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for d in ["images/train", "labels/train", "images/val", "imgs"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        let sib = |d: &str| sibling_labels_dir(&root.join(d));
        assert_eq!(sib("images/train"), Some(root.join("labels/train")));
        assert_eq!(sib("images"), Some(root.join("labels")));
        assert_eq!(sib("images/val"), None, "labels/val does not exist");
        assert_eq!(sib("imgs"), None);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn data_yaml_classes() {
        let map = "path: /x\ntrain: images\nnc: 3\nnames:\n  0: seamark\n  2: ship\n  1: boat\n";
        assert_eq!(parse_data_yaml(map).unwrap(), ["seamark", "boat", "ship"]);
        let flow = "names: ['a', b]\n";
        assert_eq!(parse_data_yaml(flow).unwrap(), ["a", "b"]);
        let block = "nc: 2\nnames:\n  - x\n  - y\n";
        assert_eq!(parse_data_yaml(block).unwrap(), ["x", "y"]);
        assert!(parse_data_yaml("nc: 3\nnames: [a, b]\n").is_err());
        assert!(parse_data_yaml("train: images\n").is_err());
    }
}
