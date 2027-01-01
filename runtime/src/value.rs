//! Runtime values and their JSON conversion.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, RwLock};

use serde_json::{Map, Number, Value as Json};
use telvax_hir::hir::{self, LocalId};
use telvax_hir::{Prim, Ty};

/// A fast hasher for the short names the interpreter looks up on every call (FNV-1a). The default
/// one is built to resist attackers who choose the keys, and these keys come from the program.
#[derive(Debug, Clone, Copy)]
pub struct NameHasher(u64);

impl Default for NameHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for NameHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 ^= u64::from(*b);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }

    // The default methods hash each integer byte by byte. A Set[Int] hashes two of them per
    // lookup (the variant and the value), so combine each in one multiply instead.
    fn write_u64(&mut self, i: u64) {
        self.0 ^= i;
        self.0 = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    fn write_isize(&mut self, i: isize) {
        self.write_u64(i as u64);
    }

    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u64);
    }
}

pub type NameMap<V> = HashMap<String, V, std::hash::BuildHasherDefault<NameHasher>>;

/// The locals of one call. A function has a handful, so a short list searched from the end (the
/// newest first) is faster than hashing each name. The list is taken from a pool of the thread and
/// goes back to it when the call ends, so a call does not allocate for its locals.
#[derive(Debug, Default)]
pub struct Env(Vec<(LocalId, Value)>);

thread_local! {
    static ENV_POOL: std::cell::RefCell<Vec<Vec<(LocalId, Value)>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Lists kept by a thread for the next calls, and the longest one worth keeping.
const ENV_POOL_SIZE: usize = 128;
const ENV_KEEP: usize = 64;

impl Drop for Env {
    fn drop(&mut self) {
        let mut list = std::mem::take(&mut self.0);
        list.clear();
        if list.capacity() > 0 && list.capacity() <= ENV_KEEP {
            // At the end of a thread the pool may already be gone: then the list is just freed.
            let _ = ENV_POOL.try_with(|pool| {
                if let Ok(mut pool) = pool.try_borrow_mut()
                    && pool.len() < ENV_POOL_SIZE
                {
                    pool.push(list);
                }
            });
        }
    }
}

impl Clone for Env {
    fn clone(&self) -> Self {
        let mut copy = Env::with_capacity(self.0.len());
        copy.0.extend(self.0.iter().cloned());
        copy
    }
}

/// The arguments of a call: up to four live on the stack, with no allocation.
pub type Args = smallvec::SmallVec<[Value; 4]>;

impl Env {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    pub fn with_capacity(n: usize) -> Self {
        let mut list = ENV_POOL
            .try_with(|pool| pool.try_borrow_mut().ok().and_then(|mut p| p.pop()))
            .ok()
            .flatten()
            .unwrap_or_default();
        list.reserve(n);
        Self(list)
    }

    pub fn get(&self, id: &LocalId) -> Option<&Value> {
        self.0.iter().rev().find(|(k, _)| k == id).map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = &(LocalId, Value)> {
        self.0.iter()
    }

    pub fn insert(&mut self, id: LocalId, v: Value) {
        match self.0.iter_mut().rev().find(|(k, _)| *k == id) {
            Some(slot) => slot.1 = v,
            None => self.0.push((id, v)),
        }
    }

    /// Adds a binding that is known not to be in the list yet (the parameters of a call).
    pub fn push(&mut self, id: LocalId, v: Value) {
        self.0.push((id, v));
    }

    pub fn extend(&mut self, items: impl IntoIterator<Item = (LocalId, Value)>) {
        for (id, v) in items {
            self.insert(id, v);
        }
    }
}

#[derive(Debug, Clone)]
pub struct StructVal {
    pub name: String,
    pub fields: Vec<(String, Value)>,
}

#[derive(Debug, Clone)]
pub struct EnumVal {
    /// Borrowed for the names the runtime makes itself (`Option`, `Some`), so those do not allocate.
    pub name: std::borrow::Cow<'static, str>,
    pub variant: std::borrow::Cow<'static, str>,
    /// Where the enum declares the variant: the first is 0. It orders the keys of a `Map`.
    pub index: u32,
    /// One field is kept in the value itself, so `Some(x)` is a single allocation.
    pub fields: smallvec::SmallVec<[Value; 1]>,
}

/// Orders two numbers, strings, bools or durations (numbers compare as numbers, `NaN` last;
/// durations compare by their seconds).
pub fn compare(a: &Value, b: &Value) -> Result<std::cmp::Ordering, String> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => Ok(x.total_cmp(y)),
        (Value::Int(x), Value::Float(y)) => Ok((*x as f64).total_cmp(y)),
        (Value::Float(x), Value::Int(y)) => Ok(x.total_cmp(&(*y as f64))),
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(y)),
        (Value::Native(Native::Duration(x)), Value::Native(Native::Duration(y))) => {
            Ok(x.total_cmp(y))
        }
        _ => Err(format!(
            "cannot compare {} with {}: this needs numbers, strings or bools",
            a.type_name(),
            b.type_name()
        )),
    }
}

/// A map key: strings, integers, booleans and the variants of an enum that hold no values (what
/// the checker allows), ordered so that iteration and JSON output are deterministic.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MapKey {
    Bool(bool),
    Int(i64),
    Str(Arc<str>),
    /// The enum and the variant.
    /// The enum, where it declares the variant, and the variant: keys go in the order declared.
    Variant(Arc<str>, u32, Arc<str>),
    /// A tuple key, with the keys of its parts.
    Tuple(Arc<Vec<MapKey>>),
    /// A struct key: its type and its field names and keys, in declaration order.
    Struct(Arc<str>, Arc<Vec<(Arc<str>, MapKey)>>),
    /// An enum key whose variant holds values.
    EnumWith(Arc<str>, u32, Arc<str>, Arc<Vec<MapKey>>),
}

impl MapKey {
    pub fn from_value(v: &Value) -> Result<MapKey, String> {
        match v {
            Value::Bool(b) => Ok(MapKey::Bool(*b)),
            Value::Int(i) => Ok(MapKey::Int(*i)),
            Value::Str(s) => Ok(MapKey::Str(s.clone())),
            Value::Enum(e) if e.name != "Option" && e.fields.is_empty() => Ok(MapKey::Variant(
                e.name.to_string().into(),
                e.index,
                e.variant.to_string().into(),
            )),
            Value::Enum(e) if e.name != "Option" => Ok(MapKey::EnumWith(
                e.name.to_string().into(),
                e.index,
                e.variant.to_string().into(),
                Arc::new(
                    e.fields
                        .iter()
                        .map(MapKey::from_value)
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            )),
            Value::Tuple(items) => Ok(MapKey::Tuple(Arc::new(
                items
                    .iter()
                    .map(MapKey::from_value)
                    .collect::<Result<Vec<_>, _>>()?,
            ))),
            Value::Struct(s) => Ok(MapKey::Struct(
                s.name.clone().into(),
                Arc::new(
                    s.fields
                        .iter()
                        .map(|(name, value)| {
                            MapKey::from_value(value).map(|key| (name.clone().into(), key))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            )),
            other => Err(format!(
                "a Map key must be a Text, an Int, a Bool, an enum, a tuple or a struct, found {}",
                other.type_name()
            )),
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            MapKey::Bool(b) => Value::Bool(*b),
            MapKey::Int(i) => Value::Int(*i),
            MapKey::Str(s) => Value::Str(s.clone()),
            MapKey::Variant(name, index, variant) => Value::Enum(Arc::new(EnumVal {
                name: name.to_string().into(),
                variant: variant.to_string().into(),
                index: *index,
                fields: Default::default(),
            })),
            MapKey::Tuple(parts) => {
                Value::Tuple(Arc::new(parts.iter().map(|k| k.to_value()).collect()))
            }
            MapKey::Struct(name, fields) => Value::Struct(Arc::new(StructVal {
                name: name.to_string(),
                fields: fields
                    .iter()
                    .map(|(n, k)| (n.to_string(), k.to_value()))
                    .collect(),
            })),
            MapKey::EnumWith(name, index, variant, fields) => Value::Enum(Arc::new(EnumVal {
                name: name.to_string().into(),
                variant: variant.to_string().into(),
                index: *index,
                fields: fields.iter().map(|k| k.to_value()).collect(),
            })),
        }
    }

    /// JSON objects only have string keys.
    pub fn json_key(&self) -> String {
        match self {
            MapKey::Bool(b) => b.to_string(),
            MapKey::Int(i) => i.to_string(),
            MapKey::Str(s) => s.to_string(),
            MapKey::Variant(_, _, variant) => variant.to_string(),
            // JSON objects only have string keys: a composite key is shown by its structure.
            key => format!("{key:?}"),
        }
    }
}

/// A `Map<K, V>`: a reference value like `Vec`, so copies share the same entries.
#[derive(Debug, Default)]
pub struct MapVal(RwLock<MapData>);

/// The entries in key order, and, once the map is big and is being read, a hash table of the same
/// entries so that a lookup does not compare the key with a dozen others.
#[derive(Debug, Default)]
struct MapData {
    tree: std::collections::BTreeMap<MapKey, Value>,
    index: Option<HashMap<MapKey, Value, std::hash::BuildHasherDefault<NameHasher>>>,
}

/// Maps with fewer entries than this are only looked up in the tree.
const MAP_INDEX_MIN: usize = 32;

impl MapVal {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, MapData> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, MapData> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }

    pub fn insert(&self, k: MapKey, v: Value) {
        let mut data = self.write();
        if let Some(index) = &mut data.index {
            index.insert(k.clone(), v.clone());
        }
        data.tree.insert(k, v);
    }

    /// Looks `k` up and gives what `found` makes of it, building the hash table first if the map is
    /// big and has none.
    fn lookup<R>(&self, k: &MapKey, found: impl Fn(Option<&Value>) -> R) -> R {
        {
            let data = self.read();
            if data.tree.len() < MAP_INDEX_MIN {
                return found(data.tree.get(k));
            }
            if let Some(index) = &data.index {
                return found(index.get(k));
            }
        }
        let mut data = self.write();
        if data.index.is_none() {
            let index = data
                .tree
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            data.index = Some(index);
        }
        match &data.index {
            Some(index) => found(index.get(k)),
            None => found(data.tree.get(k)),
        }
    }

    pub fn get(&self, k: &MapKey) -> Option<Value> {
        self.lookup(k, |v| v.cloned())
    }

    pub fn remove(&self, k: &MapKey) -> Option<Value> {
        let mut data = self.write();
        if let Some(index) = &mut data.index {
            index.remove(k);
        }
        data.tree.remove(k)
    }

    pub fn contains(&self, k: &MapKey) -> bool {
        self.lookup(k, |v| v.is_some())
    }

    pub fn len(&self) -> usize {
        self.read().tree.len()
    }

    pub fn is_empty(&self) -> bool {
        self.read().tree.is_empty()
    }

    /// A copy of the entries in key order.
    pub fn entries(&self) -> Vec<(MapKey, Value)> {
        self.read()
            .tree
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
}

/// A `Set[T]`: a reference value like `Map`, so copies share the same elements. Membership is a
/// hash lookup, or a direct bit test when every key so far is a small non-negative `Int`. The key
/// order used by `to_list`, `show` and JSON is built only when it is read.
#[derive(Debug, Default)]
pub struct SetVal(RwLock<SetData>);

/// The hash table behind a `Set`; exposed so set algebra combines two tables directly.
pub type SetIndex = HashSet<MapKey, std::hash::BuildHasherDefault<NameHasher>>;

/// Non-negative `Int` keys below this bound live in a bitmap instead of the hash table. 2^20 bits
/// is 128 KiB at the largest, which covers dense id ranges with no hash and no 32-byte `MapKey`.
const DENSE_LIMIT: i64 = 1 << 20;

/// The bitmap behind a dense `Set[Int]`. It grows with the largest inserted id, so a small set
/// does not pay for the whole range up front.
#[derive(Debug, Default)]
struct DenseSet {
    words: Vec<u64>,
    len: usize,
}

impl DenseSet {
    /// Sets the bit for `i`, returning true when it was not present already.
    fn insert(&mut self, i: i64) -> bool {
        let (word, bit) = (i as usize / 64, i as usize % 64);
        if self.words.len() <= word {
            self.words.resize(word + 1, 0);
        }
        let mask = 1u64 << bit;
        if self.words[word] & mask != 0 {
            return false;
        }
        self.words[word] |= mask;
        self.len += 1;
        true
    }

    fn contains(&self, i: i64) -> bool {
        let (word, bit) = (i as usize / 64, i as usize % 64);
        self.words.get(word).is_some_and(|w| w & (1u64 << bit) != 0)
    }

    fn remove(&mut self, i: i64) {
        let (word, bit) = (i as usize / 64, i as usize % 64);
        if let Some(w) = self.words.get_mut(word) {
            let mask = 1u64 << bit;
            if *w & mask != 0 {
                *w &= !mask;
                self.len -= 1;
            }
        }
    }

    /// The keys in ascending order, the same order `MapKey::Int` sorts to.
    fn keys(&self) -> impl Iterator<Item = MapKey> + '_ {
        self.words.iter().enumerate().flat_map(|(w, word)| {
            (0..64)
                .filter(move |b| word & (1u64 << b) != 0)
                .map(move |b| MapKey::Int((w * 64 + b) as i64))
        })
    }

    fn or_with(&mut self, other: &DenseSet) {
        if self.words.len() < other.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        for (w, word) in other.words.iter().enumerate() {
            self.words[w] |= word;
        }
        self.recount();
    }

    fn and_with(&mut self, other: &DenseSet) {
        for (w, word) in self.words.iter_mut().enumerate() {
            *word &= other.words.get(w).copied().unwrap_or(0);
        }
        self.recount();
    }

    fn and_not_with(&mut self, other: &DenseSet) {
        for (w, word) in self.words.iter_mut().enumerate() {
            *word &= !other.words.get(w).copied().unwrap_or(0);
        }
        self.recount();
    }

    fn is_subset_of(&self, other: &DenseSet) -> bool {
        self.words
            .iter()
            .enumerate()
            .all(|(w, word)| *word & !other.words.get(w).copied().unwrap_or(0) == 0)
    }

    fn recount(&mut self) {
        self.len = self.words.iter().map(|w| w.count_ones() as usize).sum();
    }
}

#[derive(Debug, Default)]
struct SetData {
    /// The general hash table, for every key that is not a dense `Int`.
    hash: SetIndex,
    /// Active dense storage, while every key so far is a small non-negative `Int`.
    dense: Option<DenseSet>,
    /// Once the hash table is needed the set stays there: a set never mixes the two stores.
    hash_only: bool,
    /// The keys in order, built on demand and thrown away on the next change.
    ordered: Option<Vec<MapKey>>,
}

impl SetData {
    /// Moves every dense key into the hash table, for good.
    fn move_to_hash(&mut self) {
        if let Some(dense) = self.dense.take() {
            self.hash.extend(dense.keys());
        }
        self.hash_only = true;
    }

    fn insert_key(&mut self, key: MapKey) {
        self.ordered = None;
        match key {
            MapKey::Int(i) if !self.hash_only && (0..DENSE_LIMIT).contains(&i) => {
                self.dense.get_or_insert_with(DenseSet::default).insert(i);
            }
            other => {
                self.move_to_hash();
                self.hash.insert(other);
            }
        }
    }

    fn insert_int(&mut self, i: i64) {
        self.ordered = None;
        if !self.hash_only && (0..DENSE_LIMIT).contains(&i) {
            self.dense.get_or_insert_with(DenseSet::default).insert(i);
        } else {
            self.move_to_hash();
            self.hash.insert(MapKey::Int(i));
        }
    }

    fn contains_key(&self, key: &MapKey) -> bool {
        if let MapKey::Int(i) = key
            && let Some(dense) = &self.dense
            && (0..DENSE_LIMIT).contains(i)
        {
            return dense.contains(*i);
        }
        self.hash.contains(key)
    }

    fn contains_int(&self, i: i64) -> bool {
        if let Some(dense) = &self.dense
            && (0..DENSE_LIMIT).contains(&i)
        {
            return dense.contains(i);
        }
        self.hash.contains(&MapKey::Int(i))
    }

    fn len(&self) -> usize {
        match &self.dense {
            Some(d) => d.len,
            None => self.hash.len(),
        }
    }

    fn keys(&self) -> Vec<MapKey> {
        match &self.dense {
            Some(d) => d.keys().collect(),
            None => self.hash.iter().cloned().collect(),
        }
    }
}

impl SetVal {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, SetData> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, SetData> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }

    pub fn insert(&self, item: MapKey) {
        self.write().insert_key(item);
    }

    /// Inserts a program value directly: an `Int` takes the bitmap path with no `MapKey`.
    pub fn insert_value(&self, value: &Value) -> Result<(), String> {
        match value {
            Value::Int(i) => {
                self.write().insert_int(*i);
                Ok(())
            }
            other => {
                let key = MapKey::from_value(other)?;
                self.write().insert_key(key);
                Ok(())
            }
        }
    }

    /// Inserts a list of program values in one lock and one pass: no intermediate `Vec<MapKey>`.
    pub fn insert_values(&self, items: &[Value]) -> Result<(), String> {
        let mut data = self.write();
        for item in items {
            match item {
                Value::Int(i) => data.insert_int(*i),
                other => {
                    let key = MapKey::from_value(other)?;
                    data.insert_key(key);
                }
            }
        }
        Ok(())
    }

    pub fn contains_value(&self, value: &Value) -> Result<bool, String> {
        match value {
            Value::Int(i) => Ok(self.read().contains_int(*i)),
            other => {
                let key = MapKey::from_value(other)?;
                Ok(self.read().contains_key(&key))
            }
        }
    }

    pub fn contains_values(&self, items: &[Value]) -> Result<Vec<bool>, String> {
        let data = self.read();
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(match item {
                Value::Int(i) => data.contains_int(*i),
                other => data.contains_key(&MapKey::from_value(other)?),
            });
        }
        Ok(out)
    }

    pub fn count_values(&self, items: &[Value]) -> Result<u64, String> {
        let data = self.read();
        let mut count = 0u64;
        for item in items {
            count += u64::from(match item {
                Value::Int(i) => data.contains_int(*i),
                other => data.contains_key(&MapKey::from_value(other)?),
            });
        }
        Ok(count)
    }

    /// One write lock for a whole batch, instead of one per item.
    pub fn insert_all(&self, items: impl IntoIterator<Item = MapKey>) {
        let mut data = self.write();
        for item in items {
            data.insert_key(item);
        }
    }

    pub fn remove(&self, item: &MapKey) {
        let mut data = self.write();
        data.ordered = None;
        match item {
            MapKey::Int(i)
                if !data.hash_only && (0..DENSE_LIMIT).contains(i) && data.dense.is_some() =>
            {
                if let Some(dense) = data.dense.as_mut() {
                    dense.remove(*i);
                }
            }
            other => {
                data.move_to_hash();
                data.hash.remove(other);
            }
        }
    }

    pub fn contains(&self, item: &MapKey) -> bool {
        self.read().contains_key(item)
    }

    pub fn len(&self) -> usize {
        self.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The elements in key order, for `to_list`, `show`, JSON and equality.
    pub fn items(&self) -> Vec<MapKey> {
        {
            let data = self.read();
            if let Some(ordered) = &data.ordered {
                return ordered.clone();
            }
        }
        let mut data = self.write();
        if data.ordered.is_none() {
            let mut ordered = data.keys();
            if data.dense.is_none() {
                ordered.sort();
            }
            data.ordered = Some(ordered);
        }
        data.ordered.clone().unwrap_or_default()
    }

    /// Puts a dense set in hash form. Both forms hold the same keys in the same order; this makes
    /// it possible to test that the two representations agree.
    pub fn force_hash(&self) {
        self.write().move_to_hash();
    }

    /// Each operation builds one new set; it never clones a whole table to then insert it into
    /// another. Both locks are held for the duration of the operation.
    pub fn union(&self, other: &SetVal) -> SetVal {
        let (a, b) = (self.read(), other.read());
        if let (Some(x), Some(y)) = (&a.dense, &b.dense) {
            let mut dense = DenseSet {
                words: x.words.clone(),
                len: x.len,
            };
            dense.or_with(y);
            return SetVal::from_dense(dense);
        }
        let mut hash = SetIndex::with_capacity_and_hasher(a.len() + b.len(), Default::default());
        hash.extend(a.hash.iter().cloned());
        hash.extend(b.hash.iter().cloned());
        if let Some(d) = &a.dense {
            hash.extend(d.keys());
        }
        if let Some(d) = &b.dense {
            hash.extend(d.keys());
        }
        SetVal::from_index(hash)
    }

    pub fn intersection(&self, other: &SetVal) -> SetVal {
        let (a, b) = (self.read(), other.read());
        if let (Some(x), Some(y)) = (&a.dense, &b.dense) {
            let mut dense = DenseSet {
                words: x.words.clone(),
                len: x.len,
            };
            dense.and_with(y);
            return SetVal::from_dense(dense);
        }
        let mut hash = SetIndex::with_capacity_and_hasher(a.len().min(b.len()), Default::default());
        if a.len() <= b.len() {
            for k in a.keys() {
                if b.contains_key(&k) {
                    hash.insert(k);
                }
            }
        } else {
            for k in b.keys() {
                if a.contains_key(&k) {
                    hash.insert(k);
                }
            }
        }
        SetVal::from_index(hash)
    }

    pub fn difference(&self, other: &SetVal) -> SetVal {
        let (a, b) = (self.read(), other.read());
        if let (Some(x), Some(y)) = (&a.dense, &b.dense) {
            let mut dense = DenseSet {
                words: x.words.clone(),
                len: x.len,
            };
            dense.and_not_with(y);
            return SetVal::from_dense(dense);
        }
        let mut hash = SetIndex::with_capacity_and_hasher(a.len(), Default::default());
        for k in a.keys() {
            if !b.contains_key(&k) {
                hash.insert(k);
            }
        }
        SetVal::from_index(hash)
    }

    pub fn is_subset(&self, other: &SetVal) -> bool {
        let (a, b) = (self.read(), other.read());
        if let (Some(x), Some(y)) = (&a.dense, &b.dense) {
            return x.is_subset_of(y);
        }
        a.keys().iter().all(|k| b.contains_key(k))
    }

    fn from_index(hash: SetIndex) -> SetVal {
        SetVal(RwLock::new(SetData {
            hash,
            dense: None,
            hash_only: true,
            ordered: None,
        }))
    }

    fn from_dense(dense: DenseSet) -> SetVal {
        SetVal(RwLock::new(SetData {
            hash: SetIndex::default(),
            dense: Some(dense),
            hash_only: false,
            ordered: None,
        }))
    }
}

/// A read-only view of `VecVal`'s storage, used by vectorized numeric kernels (RFC 0047 §4).
#[derive(Debug)]
pub enum VecStorageRef<'a> {
    Boxed(&'a [Value]),
    F64(&'a [f64]),
    F64Rows { data: &'a [f64], width: usize },
    I64(&'a [i64]),
    RowView(&'a Arc<TableVal>),
    I64Range { start: i64, end: i64 },
}

#[derive(Debug)]
pub(crate) enum VecStorage {
    Boxed(Vec<Value>),
    /// Compact `List[Float]` storage: one `f64` per element, no `Value` boxing.
    F64(Vec<f64>),
    /// Compact `List[List[Float]]` storage of fixed-width rows, row-major.
    F64Rows {
        data: Vec<f64>,
        width: usize,
    },
    /// Compact `List[Int]` storage: one `i64` per element.
    I64(Vec<i64>),
    /// Zero-copy `List[Row]` view over the Arrow buffers of a table.
    RowView(Arc<TableVal>),
    /// Compact `List[Int]` produced by `range(start, end)`.
    I64Range {
        start: i64,
        end: i64,
    },
}

impl Default for VecStorage {
    fn default() -> Self {
        Self::Boxed(Vec::new())
    }
}

/// Shared, mutable element storage of a `Vec`.
///
/// Numeric vectors and Arrow-backed row views use compact storage so bulk pipelines avoid
/// per-element `Value` boxing. Any mutating operation materialises boxed storage first, so value
/// semantics are identical to an ordinary `Vec<Value>`.
#[derive(Debug, Default)]
pub struct VecVal(RwLock<VecStorage>);

impl VecVal {
    pub fn new(items: Vec<Value>) -> Self {
        Self(RwLock::new(VecStorage::Boxed(items)))
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, VecStorage> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn write(&self) -> std::sync::RwLockWriteGuard<'_, VecStorage> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this vector has no other live reference, so a consumer may safely mutate it in
    /// place instead of allocating a copy.
    pub(crate) fn is_unique(arc: &Arc<Self>) -> bool {
        Arc::strong_count(arc) == 1 && Arc::weak_count(arc) == 0
    }

    /// Borrows the storage once under the read lock, without boxing numeric elements.
    pub fn with_storage<R>(&self, f: impl FnOnce(VecStorageRef<'_>) -> R) -> R {
        match &*self.read() {
            VecStorage::Boxed(xs) => f(VecStorageRef::Boxed(xs)),
            VecStorage::F64(xs) => f(VecStorageRef::F64(xs)),
            VecStorage::F64Rows { data, width } => f(VecStorageRef::F64Rows {
                data,
                width: *width,
            }),
            VecStorage::I64(xs) => f(VecStorageRef::I64(xs)),
            VecStorage::RowView(t) => f(VecStorageRef::RowView(t)),
            VecStorage::I64Range { start, end } => f(VecStorageRef::I64Range {
                start: *start,
                end: *end,
            }),
        }
    }

    /// Moves the backing `Vec<f64>` out of a uniquely owned compact float vector. Returns the
    /// original `Value` untouched when it is shared or not compact, so copy-on-write semantics
    /// stay intact and callers can safely reuse the buffer they own.
    pub(crate) fn take_f64_vec(v: Value) -> Result<Vec<f64>, Value> {
        let Value::Vec(arc) = v else {
            return Err(v);
        };
        match Arc::try_unwrap(arc) {
            Ok(vv) => {
                let storage = vv.0.into_inner().unwrap_or_else(|e| e.into_inner());
                match storage {
                    VecStorage::F64(xs) | VecStorage::F64Rows { data: xs, .. } => Ok(xs),
                    other => Err(Value::Vec(Arc::new(VecVal(RwLock::new(other))))),
                }
            }
            Err(arc) => Err(Value::Vec(arc)),
        }
    }

    pub fn from_f64(items: Vec<f64>) -> Arc<Self> {
        Arc::new(Self(RwLock::new(VecStorage::F64(items))))
    }

    pub fn from_f64_rows(data: Vec<f64>, width: usize) -> Arc<Self> {
        Arc::new(Self(RwLock::new(VecStorage::F64Rows { data, width })))
    }

    pub fn from_i64(items: Vec<i64>) -> Arc<Self> {
        Arc::new(Self(RwLock::new(VecStorage::I64(items))))
    }

    pub fn from_row_view(t: Arc<TableVal>) -> Arc<Self> {
        Arc::new(Self(RwLock::new(VecStorage::RowView(t))))
    }

    pub fn from_i64_range(start: i64, end: i64) -> Arc<Self> {
        Arc::new(Self(RwLock::new(VecStorage::I64Range { start, end })))
    }

    fn as_boxed_mut(storage: &mut VecStorage) -> &mut Vec<Value> {
        match storage {
            VecStorage::Boxed(xs) => xs,
            other => {
                let items = std::mem::replace(other, VecStorage::Boxed(Vec::new()));
                let boxed = match items {
                    VecStorage::Boxed(xs) => xs,
                    VecStorage::F64(xs) => xs.into_iter().map(Value::Float).collect(),
                    VecStorage::I64(xs) => xs.into_iter().map(Value::Int).collect(),
                    VecStorage::F64Rows { data, width } => {
                        if width == 0 {
                            Vec::new()
                        } else {
                            data.chunks_exact(width)
                                .map(|row| Value::f64_vec(row.to_vec()))
                                .collect()
                        }
                    }
                    VecStorage::RowView(t) => (0..t.rows())
                        .map(|i| t.row(i).unwrap_or(Value::Unit))
                        .collect(),
                    VecStorage::I64Range { start, end } => (start..end).map(Value::Int).collect(),
                };
                *other = VecStorage::Boxed(boxed);
                match other {
                    VecStorage::Boxed(xs) => xs,
                    _ => unreachable!(),
                }
            }
        }
    }

    #[allow(clippy::manual_checked_ops)]
    pub fn len(&self) -> usize {
        match &*self.read() {
            VecStorage::Boxed(xs) => xs.len(),
            VecStorage::F64(xs) => xs.len(),
            VecStorage::I64(xs) => xs.len(),
            VecStorage::F64Rows { data, width } => {
                if *width == 0 {
                    0
                } else {
                    data.len() / *width
                }
            }
            VecStorage::RowView(t) => t.rows(),
            VecStorage::I64Range { start, end } => (*end - *start).max(0) as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, i: usize) -> Option<Value> {
        match &*self.read() {
            VecStorage::Boxed(xs) => xs.get(i).cloned(),
            VecStorage::F64(xs) => xs.get(i).copied().map(Value::Float),
            VecStorage::I64(xs) => xs.get(i).copied().map(Value::Int),
            VecStorage::F64Rows { data, width } => {
                if *width == 0 {
                    return None;
                }
                let rows = data.len() / *width;
                if i >= rows {
                    return None;
                }
                Some(Value::f64_vec(data[i * *width..(i + 1) * *width].to_vec()))
            }
            VecStorage::RowView(t) => {
                if i >= t.rows() {
                    None
                } else {
                    Some(t.row(i).unwrap_or(Value::Unit))
                }
            }
            VecStorage::I64Range { start, end } => {
                let v = start.checked_add(i64::try_from(i).ok()?)?;
                if v < *start || v >= *end {
                    None
                } else {
                    Some(Value::Int(v))
                }
            }
        }
    }

    pub fn pop(&self) -> Option<Value> {
        Self::as_boxed_mut(&mut self.write()).pop()
    }

    pub fn reverse(&self) {
        Self::as_boxed_mut(&mut self.write()).reverse();
    }

    /// Sorts numbers or strings in place (numbers compare as numbers, `NaN` last).
    pub fn sort(&self) -> Result<(), String> {
        let mut guard = self.write();
        let items = Self::as_boxed_mut(&mut guard);
        let ordering = |a: &Value, b: &Value| match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(x.cmp(y)),
            (Value::Float(x), Value::Float(y)) => Ok(x.total_cmp(y)),
            (Value::Int(x), Value::Float(y)) => Ok((*x as f64).total_cmp(y)),
            (Value::Float(x), Value::Int(y)) => Ok(x.total_cmp(&(*y as f64))),
            (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
            (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(y)),
            _ => Err(format!(
                "cannot sort {} against {}: `sort` needs numbers, strings or bools",
                a.type_name(),
                b.type_name()
            )),
        };
        let mut failure = None;
        items.sort_by(|a, b| {
            ordering(a, b).unwrap_or_else(|e| {
                failure.get_or_insert(e);
                std::cmp::Ordering::Equal
            })
        });
        failure.map_or(Ok(()), Err)
    }

    /// Appends owned `items` in place when no other `Value` shares this vector; otherwise returns
    /// the items back so the caller can build a new list without cloning them.
    pub fn try_append_owned_in_place(
        this: &Arc<Self>,
        items: Vec<Value>,
    ) -> Result<(), Vec<Value>> {
        if Arc::strong_count(this) != 1 {
            return Err(items);
        }
        let mut guard = this.write();
        Self::as_boxed_mut(&mut guard).extend(items);
        Ok(())
    }

    /// Appends `items` to the shared storage only when no other `Value` shares this vector.
    /// When the vector is uniquely owned, appending in place is indistinguishable from building
    /// a new list with `concat` and gives amortized O(1) append instead of O(n) copying.
    pub fn try_append_in_place(this: &Arc<Self>, items: &[Value]) -> bool {
        if Arc::strong_count(this) != 1 {
            return false;
        }
        let mut guard = this.write();
        Self::as_boxed_mut(&mut guard).extend_from_slice(items);
        true
    }

    /// Whether some element equals `needle`, looked at in place (no copy of the list).
    pub fn contains(&self, needle: &Value) -> bool {
        self.snapshot().iter().any(|x| x.equals(needle))
    }

    pub fn push(&self, v: Value) {
        Self::as_boxed_mut(&mut self.write()).push(v);
    }

    /// Replaces element `i`; `false` when out of bounds.
    pub fn set(&self, i: usize, v: Value) -> bool {
        let mut guard = self.write();
        let items = Self::as_boxed_mut(&mut guard);
        if let Some(slot) = items.get_mut(i) {
            *slot = v;
            true
        } else {
            false
        }
    }

    /// Replaces the whole vector in one lock (used by the native sort fast path).
    pub fn set_all(&self, items: Vec<Value>) {
        *self.write() = VecStorage::Boxed(items);
    }

    /// Inserts `v` at `i`, shifting the rest; `false` when `i` is past the end.
    pub fn insert_at(&self, i: usize, v: Value) -> bool {
        let mut guard = self.write();
        let items = Self::as_boxed_mut(&mut guard);
        if i > items.len() {
            return false;
        }
        items.insert(i, v);
        true
    }

    /// Removes and returns element `i`; `None` when out of bounds.
    pub fn remove_at(&self, i: usize) -> Option<Value> {
        let mut guard = self.write();
        let items = Self::as_boxed_mut(&mut guard);
        if i >= items.len() {
            return None;
        }
        Some(items.remove(i))
    }

    /// Reads the elements without copying the list, for bulk operations.
    pub fn with_slice<R>(&self, f: impl FnOnce(&[Value]) -> R) -> R {
        match &*self.read() {
            VecStorage::Boxed(xs) => f(xs),
            other => {
                let boxed = match other {
                    VecStorage::Boxed(xs) => xs.clone(),
                    VecStorage::F64(xs) => xs.iter().copied().map(Value::Float).collect(),
                    VecStorage::I64(xs) => xs.iter().copied().map(Value::Int).collect(),
                    VecStorage::F64Rows { data, width } => {
                        if *width == 0 {
                            Vec::new()
                        } else {
                            data.chunks_exact(*width)
                                .map(|row| Value::f64_vec(row.to_vec()))
                                .collect()
                        }
                    }
                    VecStorage::RowView(t) => (0..t.rows())
                        .map(|i| t.row(i).unwrap_or(Value::Unit))
                        .collect(),
                    VecStorage::I64Range { start, end } => (*start..*end).map(Value::Int).collect(),
                };
                f(&boxed)
            }
        }
    }

    /// A copy of the current elements.
    pub fn snapshot(&self) -> Vec<Value> {
        self.with_slice(|xs| xs.to_vec())
    }
}

/// Half-precision element type of a tensor (RFC 0048). Both formats are packed as 16-bit
/// little-endian bits in a `UInt16Array`; the tag disambiguates binary16 from bfloat16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalfKind {
    F16,
    BF16,
}

/// A dense tensor: a flat Arrow array (row-major) plus its shape. Cloning shares the buffer.
#[derive(Debug, Clone)]
pub struct TensorVal {
    pub shape: Vec<usize>,
    pub array: arrow::array::ArrayRef,
    /// `Some` for packed 16-bit `f16`/`bf16` buffers; `None` for ordinary Arrow arrays.
    pub half: Option<HalfKind>,
}

impl TensorVal {
    pub fn into_f64_vec(self) -> Vec<f64> {
        use arrow::array::Array;
        use arrow::datatypes::DataType;
        let Self { shape, array, half } = self;
        if half.is_none() && *array.data_type() == DataType::Float64 {
            if Arc::strong_count(&array) == 1 {
                let (_, len, _, offset, buffers, _) = array.to_data().into_parts();
                drop(array);
                if let Some(buf) = buffers.into_iter().next() {
                    return match buf.into_vec::<f64>() {
                        Ok(values) if offset == 0 && values.len() == len => values,
                        Ok(values) => values[offset..offset + len].to_vec(),
                        Err(buf) => buf.typed_data::<f64>()[offset..offset + len].to_vec(),
                    };
                }
                return Vec::new();
            }
            return Self { shape, array, half }.to_f64_vec();
        }
        Self { shape, array, half }.to_f64_vec()
    }
}

/// A columnar table; its columns follow the fields of the struct named `schema`.
#[derive(Debug, Clone)]
#[allow(clippy::type_complexity)]
pub struct TableVal {
    pub schema: String,
    batch: Arc<std::sync::OnceLock<Result<arrow::record_batch::RecordBatch, String>>>,
    /// CSV source of a table returned by `std.table.read_csv`, so a column access can decode
    /// just that column instead of the whole file.
    pub(crate) csv_source: Option<(Arc<str>, Vec<(String, Ty)>)>,
    cols: Arc<Mutex<HashMap<String, arrow::array::ArrayRef>>>,
}

impl TableVal {
    pub fn new(schema: String, batch: arrow::record_batch::RecordBatch) -> Self {
        let cell = Arc::new(std::sync::OnceLock::new());
        let _ = cell.set(Ok(batch));
        Self {
            schema,
            batch: cell,
            csv_source: None,
            cols: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn from_csv(schema: String, path: Arc<str>, fields: Vec<(String, Ty)>) -> Self {
        Self {
            schema,
            batch: Arc::new(std::sync::OnceLock::new()),
            csv_source: Some((path, fields)),
            cols: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn batch(&self) -> Result<&arrow::record_batch::RecordBatch, crate::interp::RuntimeError> {
        let res = self.batch.get_or_init(|| {
            let Some(_) = &self.csv_source else {
                return Err("table has no batch".to_string());
            };
            // Build the batch from the same cached column arrays `csv_column` returns, so a
            // column read and a full-batch read share buffers and both validate cell values.
            let (_, fields) = self.csv_source.as_ref().expect("checked");
            let schema = crate::table::schema_of(fields).map_err(|e| e.to_string())?;
            let mut cols = Vec::with_capacity(fields.len());
            for (name, _) in fields {
                let col = match self.csv_column(name) {
                    Some(Ok(col)) => col,
                    Some(Err(e)) => return Err(e.to_string()),
                    None => return Err("table has no batch".to_string()),
                };
                cols.push(col);
            }
            arrow::record_batch::RecordBatch::try_new(schema, cols).map_err(|e| e.to_string())
        });
        res.as_ref()
            .map_err(|e| crate::interp::RuntimeError::new(e.clone()))
    }

    /// Decode one column straight from the CSV, caching it for repeated reads.
    pub fn csv_column(
        &self,
        name: &str,
    ) -> Option<Result<arrow::array::ArrayRef, crate::interp::RuntimeError>> {
        let (path, fields) = self.csv_source.as_ref()?;
        if let Some(col) = self
            .cols
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
        {
            return Some(Ok(col.clone()));
        }
        let res = crate::table::read_csv_column(path, fields, name);
        if let Ok(col) = &res {
            self.cols
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.to_string(), col.clone());
        }
        Some(res)
    }
}

/// A table whose batches are read from a file only when a result is asked for.
///
/// `schema`, `fields` and the source are enough to re-open the stream; `transforms` are applied
/// batch by batch in order. A forcing point materialises the rows once and keeps them in `rows`.
#[derive(Debug, Clone)]
pub struct LazyTableVal {
    pub schema: String,
    pub fields: Vec<(String, Ty)>,
    pub source: LazySource,
    pub batch_rows: usize,
    pub transforms: Vec<LazyTransform>,
    /// The rows produced by the last full forcing point, if there was one.
    pub rows: Arc<std::sync::Mutex<Option<Vec<Value>>>>,
    /// The row count of a streaming `len`, if it was already computed.
    pub count: Arc<std::sync::Mutex<Option<usize>>>,
}

/// A source a lazy table can re-open without keeping a file handle or decoded data alive.
#[derive(Debug, Clone)]
pub enum LazySource {
    Csv(String),
    Parquet(String),
}

impl LazySource {
    pub fn path(&self) -> &str {
        match self {
            Self::Csv(p) | Self::Parquet(p) => p,
        }
    }

    pub fn is_parquet(&self) -> bool {
        matches!(self, Self::Parquet(_))
    }
}

/// One step of a lazy pipeline. The functions are closures already checked against the row type.
#[derive(Debug, Clone)]
pub enum LazyTransform {
    /// Keep the first `n` surviving rows, stopping the stream as soon as `n` is reached.
    Take(usize),
    /// Keep the rows for which the `(Row) -> Bool` closure gives `Bool(true)`.
    Filter(Value),
    /// Replace each row with the struct the `(Row) -> Row` closure gives.
    Map(Value),
}

impl LazyTableVal {
    /// A new table with one more transform, leaving the receiver and its cache unchanged.
    pub fn with_transform(&self, transform: LazyTransform) -> Self {
        Self {
            transforms: {
                let mut out = self.transforms.clone();
                out.push(transform);
                out
            },
            rows: Arc::new(std::sync::Mutex::new(None)),
            count: Arc::new(std::sync::Mutex::new(None)),
            ..self.clone()
        }
    }
}

#[derive(Debug)]
pub struct Closure {
    pub params: Arc<[LocalId]>,
    pub body: Arc<hir::Expr>,
    pub env: Env,
    /// The body as compiled code, when the closure was made by compiled code.
    pub code: Option<crate::interp::ClosureCode>,
}

#[derive(Debug, Clone)]
pub enum Value {
    Unit,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
    /// Vectors are reference values: copies of a `Vec` share the same elements.
    Vec(Arc<VecVal>),
    Struct(Arc<StructVal>),
    Enum(Arc<EnumVal>),
    Map(Arc<MapVal>),
    /// `Set[T]`: unique values with a `Map` key's types.
    Set(Arc<SetVal>),
    /// Two or more values; the fields are numbered (`pair.0`).
    Tuple(Arc<Vec<Value>>),
    Tensor(Arc<TensorVal>),
    Table(Arc<TableVal>),
    /// A table that reads its batches on demand. The checker still sees `Table[Row]`; forcing
    /// turns it into an ordinary `Table`.
    LazyTable(Arc<LazyTableVal>),
    /// A dynamic data frame backed by an Arrow table (what `Table.describe()` gives).
    Frame(Arc<TableVal>),
    Ok(Box<Value>),
    Err(Box<Value>),
    Status(u16, Arc<str>),
    Closure(Arc<Closure>),
    /// A reference to a top-level function, by name (callable, and shippable to other machines).
    Func(Arc<str>),
    /// What an `async fn` gives: work that has not run yet. `await` runs it.
    Task(Arc<TaskVal>),
    Native(Native),
}

/// The work a `Task` stands for.
#[derive(Debug)]
pub enum TaskVal {
    /// A call of an `async fn`, with its arguments.
    Call { name: String, args: Vec<Value> },
    /// `std.task.sleep(ms)`
    Sleep(u64),
    /// `std.task.gather(tasks)`: every task at the same time, the values in the same order.
    Gather(Vec<Value>),
}

impl Value {
    pub fn some(v: Value) -> Value {
        Value::option(Some(v))
    }

    pub fn none() -> Value {
        Value::option(None)
    }

    /// `Option<T>` is an enum named `Option` with the variants `Some` and `None`.
    pub fn option(v: Option<Value>) -> Value {
        Value::Enum(Arc::new(EnumVal {
            name: "Option".into(),
            variant: if v.is_some() { "Some" } else { "None" }.into(),
            index: u32::from(v.is_none()),
            fields: v.into_iter().collect(),
        }))
    }

    pub fn map(entries: Vec<(MapKey, Value)>) -> Value {
        let m = MapVal::default();
        for (k, v) in entries {
            m.insert(k, v);
        }
        Value::Map(Arc::new(m))
    }

    pub fn set(items: Vec<MapKey>) -> Value {
        let s = SetVal::default();
        s.insert_all(items);
        Value::Set(Arc::new(s))
    }

    /// A set from the result of set algebra, which already built the hash table.
    pub fn set_from_val(s: SetVal) -> Value {
        Value::Set(Arc::new(s))
    }
}

/// The method, path and headers of an HTTP request. Header names are in lower case.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestInfo {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    /// The body as it came.
    pub body: Arc<Vec<u8>>,
    /// The text fields of a form body.
    pub form: Vec<(String, String)>,
    /// The files of a `multipart/form-data` body.
    pub uploads: Vec<Arc<UploadInfo>>,
}

/// A file sent in a `multipart/form-data` body (`req.uploads()`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UploadInfo {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Arc<Vec<u8>>,
}

/// A value for a `$n` place of a SQL statement.
#[derive(Debug)]
pub(crate) enum PgParam {
    Null,
    Text(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

/// A PostgreSQL connection, opened by the first statement.
pub struct PgClient {
    pub url: String,
    #[cfg(feature = "live")]
    pub(crate) conn: Mutex<Option<postgres::Client>>,
}

impl PgClient {
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            #[cfg(feature = "live")]
            conn: Mutex::new(None),
        }
    }
}

impl std::fmt::Debug for PgClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PostgresClient")
    }
}

/// The answer of an endpoint: a status, headers and a body.
#[derive(Debug, Clone)]
pub struct ResponseVal {
    pub status: i64,
    pub headers: Vec<(String, String)>,
    pub body: Value,
    /// For `Response.text`, `Response.html` and `Response.bytes`: the body, sent as it is and not as JSON.
    /// `body` is not used.
    pub raw: Option<Vec<u8>>,
    /// For `Response.events(producer)`: the function that writes the events. The body is not used.
    pub events: Option<Value>,
    /// The answer of the rest of the chain, passed on by a middleware: its body is kept as it is,
    /// and the status and headers above are the ones to send.
    pub forward: Option<Forward>,
}

/// Something the server keeps for a `Response` that `next(req)` gave back, such as the body of the
/// route's answer. The runtime only carries it.
#[derive(Clone)]
pub struct Forward(pub Arc<dyn std::any::Any + Send + Sync>);

impl std::fmt::Debug for Forward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Forward")
    }
}

/// `next` of a middleware: runs the rest of the chain with the request and gives its answer.
#[derive(Clone)]
pub struct NextFn(pub Arc<NextCall>);

/// What `next` does when it is called.
pub type NextCall = Box<dyn Fn(Arc<RequestInfo>) -> Result<ResponseVal, String> + Send + Sync>;

impl std::fmt::Debug for NextFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Next")
    }
}

/// Where `Sink` writes: gives the text of one event to the connection and says whether the client is
/// still there.
pub type EventSink = Arc<dyn Fn(String) -> bool + Send + Sync>;

/// The object a `Response.events` producer receives.
#[derive(Clone)]
pub struct SinkVal(pub Arc<EventSink>);

impl std::fmt::Debug for SinkVal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Sink")
    }
}

/// A client of an embedding model. Behind an `Arc` so that a `Value` stays small.
#[derive(Debug)]
pub struct EmbedderVal {
    pub model: Arc<str>,
    pub endpoint: Option<Arc<str>>,
}

/// A client of a language model.
#[derive(Debug)]
pub struct LlmVal {
    pub model: Arc<str>,
    /// `(base URL, API key)` when running live; the key may be empty until `with_key` gives one.
    pub endpoint: Option<Arc<(String, String)>>,
    /// The options of `chat` and `stream`, set by the methods that give a new client.
    pub options: ChatOptions,
}

/// The options of a chat: the system prompt and what is sent with each request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatOptions {
    pub system: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub stop: Vec<String>,
    pub tools: Vec<serde_json::Value>,
    pub tool_choice: Option<String>,
    pub response_format: Option<serde_json::Value>,
}

/// The answer of a chat (`client.chat(messages)`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlmReplyVal {
    pub text: String,
    /// Why the model stopped: `stop`, `length`, `content_filter`, `tool_calls`, ...
    pub stop_reason: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    /// Tool/function calls returned by the provider, as JSON objects.
    pub tool_calls: Vec<serde_json::Value>,
}

/// Why a chat failed, as a kind the program can test and a message for people.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmErrorVal {
    /// `invalid_key`, `model_not_found`, `rate_limit`, `refused`, `timeout`, `server`, `network` or `bad_request`.
    pub kind: String,
    pub message: String,
    /// For `rate_limit`: the seconds the server asks to wait, when it says.
    pub retry_after: Option<f64>,
}

/// Cooperative handle to a background task: cancellation is observed at statement boundaries.
#[derive(Debug)]
pub struct TaskHandleVal {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    done: std::sync::atomic::AtomicBool,
    join: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl TaskHandleVal {
    pub fn new() -> Self {
        Self {
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            done: std::sync::atomic::AtomicBool::new(false),
            join: std::sync::Mutex::new(None),
        }
    }
    pub fn cancel_flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.cancel.clone()
    }
    pub fn is_done(&self) -> bool {
        self.done.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn set_done(&self) {
        self.done.store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn request_cancel(&self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn cancelled(&self) -> bool {
        self.cancel.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn set_join(&self, handle: std::thread::JoinHandle<()>) {
        *self.join.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }
}

/// Objects provided by the runtime's standard library.
#[derive(Debug, Clone)]
pub enum Native {
    /// `endpoint` is the Ollama host when running live; `None` uses the offline stand-in.
    Embedder(Arc<EmbedderVal>),
    /// `endpoint` is `(base URL, API key)` when running live.
    Llm(Arc<LlmVal>),
    /// The answer of `chat` or `stream`.
    LlmReply(Arc<LlmReplyVal>),
    /// Why `chat` or `stream` failed.
    LlmError(Arc<LlmErrorVal>),
    Db(Arc<Db>),
    Query(Arc<Query>),
    /// A SQL connection to PostgreSQL (`std.db.postgres.PostgresClient`).
    Postgres(Arc<PgClient>),
    /// A persistent local SQLite connection (`std.db.sqlite.SqliteDb`, #709).
    #[cfg(feature = "live")]
    Sqlite(Arc<std::sync::Mutex<rusqlite::Connection>>),
    /// The request an `@endpoint` function is answering.
    Request(Arc<RequestInfo>),
    /// An answer of an `@endpoint` function with its status and headers.
    Response(Arc<ResponseVal>),
    /// Writes the events of a `Response.events` stream.
    Sink(SinkVal),
    /// A cache with a size limit and an expiry (`std.cache.new`).
    Cache(Arc<CacheVal>),
    /// A cache with a size limit and an expiry (`std.cache.new`).
    /// A shared sliding-window rate limiter (`std.rate.new`).
    RateLimiter(Arc<RateLimiterVal>),
    /// A handle to a background task started by `std.task.spawn` (#706).
    TaskHandle(Arc<TaskHandleVal>),
    /// A random number generator with a seed (`std.random.Generator.new`).
    Generator(Arc<GeneratorVal>),
    /// A length of time in seconds (`std.time.duration`).
    Duration(f64),
    /// A sequence of bytes (`std.bytes`): a file of any kind, a hash, a body. It does not change.
    Bytes(Arc<Vec<u8>>),
    /// A matrix in compressed sparse row form (`std.sparse`).
    Sparse(Arc<crate::sparse::SparseVal>),
    /// A typed vector store of `f32` vectors with metadata rows (`std.vecstore`).
    VecStore(Arc<crate::vecstore::VecStoreVal>),
    /// A tensor for or from a model of `std.onnx`.
    OnnxValue(Arc<crate::onnx::OnnxValue>),
    /// A model loaded by ONNX Runtime (`std.onnx.load`, in the telvax-onnx build).
    OnnxModel(Arc<crate::onnx::ModelVal>),
    /// A native decoder-only causal language model (`std.transformer.load`).
    CausalLM(Arc<crate::transformer::CausalLM>),
    /// A key/value cache for autoregressive generation (`std.transformer.KVCache`).
    KVCache(Arc<crate::transformer::KVCache>),
    /// A Hugging Face model config (`std.transformer.Config`).
    TransformerConfig(Arc<crate::transformer::Config>),
    /// A tokenizer (`std.tokenize`).
    Tokenizer(Arc<crate::onnx::TokenizerVal>),
    /// What a tokenizer made of a text.
    Encoding(Arc<crate::onnx::EncodingVal>),
    /// `std.json.Value`: JSON whose shape is only known at run time.
    Json(Arc<Json>),
    /// `std.ml.Scaler`, fitted on training values.
    Scaler(Arc<crate::ml::ScalerVal>),
    /// `std.ml.LabelEncoder`, fitted on training values.
    LabelEncoder(Arc<crate::ml::EncoderVal>),
    /// `std.ml.Features`, fitted on a training table.
    Features(Arc<crate::ml::FeaturesVal>),
    /// `std.nn.Tape`: the recorded operations of one training step.
    NnTape(Arc<crate::nn::NnTape>),
    /// `std.nn.SGD` or `std.nn.Adam`.
    NnOptimizer(Arc<crate::nn::NnOptimizer>),
    /// Grads returned by `backward`, keyed by parameter name.
    NnGrad(Arc<crate::nn::NnGrad>),
    /// `std.autograd.Tape`: dynamic multi-call reverse-mode graph.
    AutoTape(Arc<crate::autograd::Tape>),
    /// `std.autograd.Var`: watched parameter handle.
    AutoVar(Arc<crate::autograd::VarCell>),
    /// Grads returned by `std.autograd.backward`.
    AutoGrad(Arc<crate::autograd::Grads>),
    /// `std.autograd.Var` over a device-resident tensor (RFC 0049, #622).
    #[cfg(feature = "cuda")]
    CudaVar(Arc<crate::cuda::autograd::DeviceVar>),
    /// Grads returned by `std.autograd.backward` over device tensors.
    #[cfg(feature = "cuda")]
    CudaGrads(Arc<crate::cuda::autograd::DeviceGrads>),
    /// `std.optim` autograd-integrated optimizer handle (RFC 0051).
    OptV2(Arc<crate::optim_v2::Optimizer>),
    /// `std.optim` autograd-integrated LR schedule (RFC 0051).
    ScheduleV2(Arc<crate::optim_v2::Schedule>),
    /// `std.optim` autograd-integrated gradient accumulator (RFC 0051).
    AccumulatorV2(Arc<crate::optim_v2::Accumulator>),
    /// `std.optim` autograd-integrated step report (RFC 0051).
    StepReportV2(Arc<crate::optim_v2::StepReport>),
    /// `std.optim.AdamW`: optimizer with FP32 slots.
    Opt(Arc<std::sync::RwLock<crate::optim::AdamW>>),
    /// `std.optim.CosineSchedule`: learning-rate schedule.
    Schedule(Arc<std::sync::RwLock<crate::optim::CosineSchedule>>),
    /// `std.optim.Accumulator`: gradient accumulation state.
    Accumulator(Arc<std::sync::RwLock<crate::optim::GradientAccumulator>>),
    /// `std.optim.StepReport`: what one optimizer step did.
    StepReport(Arc<crate::optim::StepReport>),
    /// `std.ml.GBDT`: a fitted histogram gradient booster.
    Gbdt(Arc<crate::gbdt::GbdtVal>),
    /// `std.ml.LogisticSGDModel`: weights and bias fitted by streaming logistic SGD (RFC 0050).
    LogisticSGDModel(Arc<crate::sgd::LogisticSGDModelVal>),
    /// `std.quantization.QuantizedTensor`: blockwise NF4 codes and absmax (RFC 0053).
    QuantizedTensor(Arc<crate::quantization::QuantizedTensor>),
    /// `std.lora.Options`: rank, alpha, dropout and targets (RFC 0053).
    LoraOptions(Arc<crate::lora::LoraOptions>),
    /// `std.lora.LoRAModel`: a causal LM with trainable low-rank adapters (RFC 0053).
    LoRAModel(Arc<std::sync::RwLock<crate::lora::LoRAModel>>),
    /// `std.lora.LoraTrainer`: optimizer slots, schedule and RNG for a training run.
    LoraTrainer(Arc<std::sync::RwLock<crate::lora::LoraTrainer>>),
    /// `std.data.Dataset`.
    Dataset(Arc<crate::data::Dataset>),
    /// `std.data.EncodedDataset`.
    EncodedDataset(Arc<crate::data::EncodedDataset>),
    /// `std.data.Batch`.
    Batch(Arc<crate::data::Batch>),
    /// `std.checkpoint.State`.
    CheckpointState(Arc<crate::checkpoint::State>),
    /// `std.eval.LatencyReport`.
    LatencyReport(Arc<crate::eval::LatencyReport>),
    /// The answer to a request of `std.http.client`.
    HttpResponse(Arc<HttpResponseVal>),
    /// A file of a form (`req.uploads()`).
    Upload(Arc<UploadInfo>),
    /// The rest of the chain, the `next` of a `@middleware` function.
    Next(NextFn),
    /// A `Tensor[f32, ..]` whose elements live on a GPU buffer (RFC 0038, #592). It is a native
    /// object, not a host tensor: passing it to an API that expects a tensor needs `to_host`.
    #[cfg(any(feature = "gpu", feature = "cuda"))]
    DeviceTensor(Arc<crate::device_tensor::DeviceTensor>),
}

/// `std.random.Generator.new(seed)`: xoshiro256** (Blackman and Vigna, 2018) with the state filled by
/// splitmix64 from the seed, so a seed gives the same numbers on every machine and in every release. Changing
/// either algorithm, or the way a number is drawn below, would change what a program prints for a seed: it is a
/// breaking change. A value is a handle: the copies of it, and the functions it is passed to, draw from one
/// sequence.
#[derive(Debug)]
pub struct GeneratorVal(Mutex<[u64; 4]>);

impl GeneratorVal {
    pub fn new(seed: i64) -> Self {
        // splitmix64 over the bits of the seed.
        let mut x = seed as u64;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self(Mutex::new([next(), next(), next(), next()]))
    }

    /// The next 64 bits of the sequence.
    pub fn next_u64(&self) -> u64 {
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// A number from 0 to `n - 1`, all equally likely (Lemire's method: the product of 64 bits by `n`, keeping
    /// the high half, and a draw is thrown away when its low half is in the part that would favour a number).
    pub fn below(&self, n: u64) -> u64 {
        if n == 0 {
            return self.next_u64();
        }
        let threshold = n.wrapping_neg() % n;
        loop {
            let m = u128::from(self.next_u64()) * u128::from(n);
            if (m as u64) >= threshold {
                return (m >> 64) as u64;
            }
        }
    }

    /// A number in `[0, 1)` with 53 random bits.
    pub fn float(&self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// The 4×`u64` xoshiro256** internal state, for resumable checkpoints (RFC 0054).
    pub fn state(&self) -> [u64; 4] {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Restores a generator from a saved xoshiro256** state.
    pub fn from_state(state: [u64; 4]) -> Self {
        Self(Mutex::new(state))
    }
}

/// What a request of `std.http.client` got back: the status, the headers (names in lower case, in the order
/// they came) and the body.
#[derive(Debug)]
pub struct HttpResponseVal {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Arc<Vec<u8>>,
}

/// One shard of a cache: the entries, and the keys in the order they were used (by a counter).
#[derive(Debug, Default)]
struct CacheShard {
    entries: HashMap<String, (Value, std::time::Instant, u64)>,
    by_use: std::collections::BTreeMap<u64, String>,
    tick: u64,
}

/// Named process-wide rate limiters, shared by every request and task (`std.rate.limit_global`).
pub fn rate_limiter_named(
    name: &str,
    max: usize,
    window: std::time::Duration,
) -> Arc<RateLimiterVal> {
    static REGISTRY: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Arc<RateLimiterVal>>>,
    > = std::sync::OnceLock::new();
    let mut map = REGISTRY
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.entry(name.to_string())
        .or_insert_with(|| Arc::new(RateLimiterVal::new(max, window)))
        .clone()
}

/// A thread-safe sliding-window rate limiter shared by tasks and `@endpoint` calls
/// (`std.rate.new(max, window_seconds)`). At most `max` calls pass in any `window`.
#[derive(Debug)]
pub struct RateLimiterVal {
    max: usize,
    window: std::time::Duration,
    hits: std::sync::Mutex<std::collections::VecDeque<std::time::Instant>>,
}

impl RateLimiterVal {
    pub fn new(max: usize, window: std::time::Duration) -> Self {
        Self {
            max: max.max(1),
            window,
            hits: std::sync::Mutex::new(std::collections::VecDeque::new()),
        }
    }

    /// Blocks until a slot is available, then records this call. Shared across all clones.
    pub fn acquire(&self) {
        loop {
            let wait = {
                let mut hits = self.hits.lock().unwrap_or_else(|e| e.into_inner());
                let now = std::time::Instant::now();
                while hits
                    .front()
                    .is_some_and(|t| now.duration_since(*t) >= self.window)
                {
                    hits.pop_front();
                }
                if hits.len() < self.max {
                    hits.push_back(now);
                    return;
                }
                self.window
                    .saturating_sub(now.duration_since(*hits.front().unwrap()))
            };
            std::thread::sleep(wait.max(std::time::Duration::from_millis(1)));
        }
    }

    /// How many calls are still allowed in the current window.
    pub fn available(&self) -> usize {
        let mut hits = self.hits.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        while hits
            .front()
            .is_some_and(|t| now.duration_since(*t) >= self.window)
        {
            hits.pop_front();
        }
        self.max.saturating_sub(hits.len())
    }
}

/// `std.cache.new(max, ttl)`: at most `max` entries, each forgotten `ttl` after it was set. The keys
/// are spread over shards, each with its own lock and its own share of `max`, so requests on every
/// core rarely wait for one another; the least recently used entry is the one of the shard.
#[derive(Debug)]
pub struct CacheVal {
    shards: Vec<Mutex<CacheShard>>,
    per_shard: usize,
    ttl: std::time::Duration,
}

impl CacheVal {
    pub fn new(max: usize, ttl: std::time::Duration) -> Self {
        let shards = (max / 256).clamp(1, 16);
        Self {
            shards: (0..shards)
                .map(|_| Mutex::new(CacheShard::default()))
                .collect(),
            per_shard: (max / shards).max(1),
            ttl,
        }
    }

    fn shard(&self, key: &str) -> std::sync::MutexGuard<'_, CacheShard> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut h);
        self.shards[h.finish() as usize % self.shards.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        let mut s = self.shard(key);
        let (stored, old) = {
            let (_, at, tick) = s.entries.get(key)?;
            (*at, *tick)
        };
        s.by_use.remove(&old);
        if stored.elapsed() >= self.ttl {
            s.entries.remove(key);
            return None;
        }
        s.tick += 1;
        let tick = s.tick;
        s.by_use.insert(tick, key.to_string());
        let entry = s.entries.get_mut(key)?;
        entry.2 = tick;
        Some(entry.0.clone())
    }

    pub fn set(&self, key: &str, value: Value) {
        let mut s = self.shard(key);
        if let Some((_, _, old)) = s.entries.remove(key) {
            s.by_use.remove(&old);
        }
        while s.entries.len() >= self.per_shard {
            let Some((_, oldest)) = s.by_use.pop_first() else {
                break;
            };
            s.entries.remove(&oldest);
        }
        s.tick += 1;
        let tick = s.tick;
        s.by_use.insert(tick, key.to_string());
        s.entries
            .insert(key.to_string(), (value, std::time::Instant::now(), tick));
    }

    pub fn remove(&self, key: &str) -> Option<Value> {
        let mut s = self.shard(key);
        let (value, at, tick) = s.entries.remove(key)?;
        s.by_use.remove(&tick);
        (at.elapsed() < self.ttl).then_some(value)
    }

    pub fn clear(&self) -> usize {
        self.shards
            .iter()
            .map(|m| {
                let mut s = m.lock().unwrap_or_else(|e| e.into_inner());
                let n = s.entries.len();
                s.entries.clear();
                s.by_use.clear();
                n
            })
            .sum()
    }

    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).entries.len())
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug)]
pub struct Doc {
    pub id: String,
    pub text: String,
    pub vector: Vec<f32>,
}

/// In-memory stand-in for a pgvector database.
#[derive(Debug, Default)]
pub struct Db {
    pub url: String,
    pub collections: Mutex<HashMap<String, Vec<Doc>>>,
    /// Set when the database is a real PostgreSQL server (live mode).
    #[cfg(feature = "live")]
    pub(crate) pg: Option<crate::services::PgStore>,
}

impl Db {
    pub fn insert(
        &self,
        collection: &str,
        id: &str,
        text: &str,
        vector: Vec<f32>,
    ) -> Result<(), crate::interp::RuntimeError> {
        #[cfg(feature = "live")]
        if let Some(pg) = &self.pg {
            return pg.insert(collection, id, text, &vector);
        }
        let mut cols = self.collections.lock().unwrap_or_else(|e| e.into_inner());
        let docs = cols.entry(collection.to_string()).or_default();
        // Upsert by id, like a primary-key conflict would.
        docs.retain(|d| d.id != id);
        docs.push(Doc {
            id: id.to_string(),
            text: text.to_string(),
            vector,
        });
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Query {
    pub db: Arc<Db>,
    pub collection: String,
    pub vector: Option<Vec<f32>>,
    pub limit: usize,
}

impl Value {
    pub fn str(s: impl Into<Arc<str>>) -> Value {
        Value::Str(s.into())
    }

    /// `a` followed by `b` as one text. A short one is put together on the stack, so it costs a single
    /// allocation, the text itself.
    pub fn concat(a: &str, b: &str) -> Value {
        let mut buf = [0u8; 256];
        let n = a.len() + b.len();
        if n <= buf.len() {
            buf[..a.len()].copy_from_slice(a.as_bytes());
            buf[a.len()..n].copy_from_slice(b.as_bytes());
            // SAFETY: `a` and `b` are `str`, and the bytes of two valid UTF-8 texts one after the other
            // are valid UTF-8.
            let joined = unsafe { std::str::from_utf8_unchecked(&buf[..n]) };
            return Value::Str(joined.into());
        }
        let mut joined = String::with_capacity(n);
        joined.push_str(a);
        joined.push_str(b);
        Value::Str(joined.into())
    }

    /// An ASCII text in lower (`upper` false) or upper case; a short one costs a single allocation.
    pub fn ascii_case(s: &str, upper: bool) -> Value {
        let mut buf = [0u8; 256];
        let n = s.len();
        if n <= buf.len() {
            buf[..n].copy_from_slice(s.as_bytes());
            if upper {
                buf[..n].make_ascii_uppercase();
            } else {
                buf[..n].make_ascii_lowercase();
            }
            // SAFETY: `s` is a `str`, and changing the case of ASCII letters only rewrites ASCII bytes,
            // so the bytes are still valid UTF-8.
            let text = unsafe { std::str::from_utf8_unchecked(&buf[..n]) };
            return Value::Str(text.into());
        }
        Value::str(if upper {
            s.to_ascii_uppercase()
        } else {
            s.to_ascii_lowercase()
        })
    }

    pub fn vec(items: Vec<Value>) -> Value {
        Value::Vec(Arc::new(VecVal::new(items)))
    }

    /// A compact `List[Float]` backed by an `f64` buffer, with no per-element `Value` boxing.
    pub fn f64_vec(items: Vec<f64>) -> Value {
        Value::Vec(VecVal::from_f64(items))
    }

    /// A compact `List[List[Float]]` of fixed-width rows, row-major.
    pub fn f64_rows(data: Vec<f64>, width: usize) -> Value {
        Value::Vec(VecVal::from_f64_rows(data, width))
    }

    /// A `List[Row]` view over the Arrow buffers of `t`.
    pub fn row_view(t: Arc<TableVal>) -> Value {
        Value::Vec(VecVal::from_row_view(t))
    }

    /// A compact `List[Int]` for `range(start, end)`.
    pub fn i64_range(start: i64, end: i64) -> Value {
        Value::Vec(VecVal::from_i64_range(start, end))
    }

    /// A compact `List[Int]` backed by an `i64` buffer.
    pub fn i64_vec(items: Vec<i64>) -> Value {
        Value::Vec(VecVal::from_i64(items))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Unit => "None",
            Value::Bool(_) => "Bool",
            Value::Int(_) => "Int",
            Value::Float(_) => "Float",
            Value::Str(_) => "Text",
            Value::Vec(_) => "List",
            Value::Struct(_) => "type",
            Value::Enum(e) if e.name == "Option" => "Option",
            Value::Enum(_) => "enum",
            Value::Map(_) => "Map",
            Value::Set(_) => "Set",
            Value::Tuple(_) => "tuple",
            Value::Tensor(_) => "Tensor",
            Value::Table(_) | Value::LazyTable(_) => "Table",
            Value::Frame(_) => "Frame",
            Value::Ok(_) | Value::Err(_) => "Result",
            Value::Status(..) => "Status",
            Value::Closure(_) | Value::Func(_) => "function",
            Value::Task(_) => "Task",
            Value::Native(_) => "object",
        }
    }

    /// Structural equality; closures and most native objects are never equal, while two
    /// `Duration`s compare by their seconds.
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Unit, Value::Unit) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) | (Value::Float(b), Value::Int(a)) => *a as f64 == *b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Vec(a), Value::Vec(b)) => {
                let (a, b) = (a.snapshot(), b.snapshot());
                a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.equals(y))
            }
            (Value::Struct(a), Value::Struct(b)) => {
                a.name == b.name
                    && a.fields.len() == b.fields.len()
                    && a.fields
                        .iter()
                        .zip(&b.fields)
                        .all(|((n1, v1), (n2, v2))| n1 == n2 && v1.equals(v2))
            }
            (Value::Enum(a), Value::Enum(b)) => {
                a.name == b.name
                    && a.variant == b.variant
                    && a.fields.iter().zip(&b.fields).all(|(x, y)| x.equals(y))
            }
            (Value::Tuple(a), Value::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.equals(y))
            }
            (Value::Map(a), Value::Map(b)) => {
                let (a, b) = (a.entries(), b.entries());
                a.len() == b.len()
                    && a.iter()
                        .zip(&b)
                        .all(|((k1, v1), (k2, v2))| k1 == k2 && v1.equals(v2))
            }
            (Value::Set(a), Value::Set(b)) => a.items() == b.items(),
            (Value::Tensor(a), Value::Tensor(b)) => a == b,
            (Value::Table(a), Value::Table(b)) => {
                a.schema == b.schema && a.batch().ok() == b.batch().ok()
            }
            (Value::LazyTable(a), Value::LazyTable(b)) => {
                a.schema == b.schema
                    && a.source.path() == b.source.path()
                    && a.source.is_parquet() == b.source.is_parquet()
                    && a.batch_rows == b.batch_rows
                    && a.transforms.len() == b.transforms.len()
            }
            (Value::Frame(a), Value::Frame(b)) => {
                a.schema == b.schema && a.batch().ok() == b.batch().ok()
            }
            (Value::Ok(a), Value::Ok(b)) | (Value::Err(a), Value::Err(b)) => a.equals(b),
            (Value::Status(a, m), Value::Status(b, n)) => a == b && m == n,
            (Value::Native(Native::Duration(a)), Value::Native(Native::Duration(b))) => a == b,
            _ => false,
        }
    }

    pub fn to_json(&self) -> Json {
        match self {
            Value::Unit => Json::Null,
            Value::Bool(b) => Json::Bool(*b),
            Value::Int(i) => Json::from(*i),
            Value::Float(f) => Number::from_f64(*f).map_or(Json::Null, Json::Number),
            Value::Str(s) => Json::String(s.to_string()),
            Value::Vec(items) => Json::Array(items.snapshot().iter().map(Value::to_json).collect()),
            Value::Struct(s) => {
                let mut m = Map::new();
                for (k, v) in &s.fields {
                    m.insert(k.clone(), v.to_json());
                }
                Json::Object(m)
            }
            // `Option<T>` is `null` for `None` and the bare value for `Some`.
            Value::Enum(e) if e.name == "Option" => match e.fields.first() {
                Some(v) => v.to_json(),
                None => Json::Null,
            },
            Value::Tuple(items) => Json::Array(items.iter().map(Value::to_json).collect()),
            Value::Set(s) => {
                Json::Array(s.items().iter().map(|k| k.to_value().to_json()).collect())
            }
            Value::Native(Native::Json(j)) => (**j).clone(),
            Value::Map(m) => Json::Object(
                m.entries()
                    .into_iter()
                    .map(|(k, v)| (k.json_key(), v.to_json()))
                    .collect(),
            ),
            Value::Enum(e) => match e.fields.as_slice() {
                [] => Json::String(e.variant.to_string()),
                [one] => serde_json::json!({ e.variant.clone(): one.to_json() }),
                many => serde_json::json!({
                    e.variant.clone(): many.iter().map(Value::to_json).collect::<Vec<_>>()
                }),
            },
            Value::Tensor(t) => {
                let single =
                    t.half.is_some() || matches!(t.dtype(), arrow::datatypes::DataType::Float32);
                tensor_json(&t.shape, &t.to_f64_vec(), single)
            }
            Value::Table(t) => t.to_json(),
            Value::LazyTable(t) => match t.rows.lock().unwrap().as_ref() {
                Some(rows) => Json::Array(rows.iter().map(Value::to_json).collect()),
                None => serde_json::json!({ "table": t.schema, "lazy": true }),
            },
            Value::Frame(t) => crate::table::frame_summary(t),
            Value::Ok(v) => v.to_json(),
            Value::Err(v) => serde_json::json!({ "error": v.to_json() }),
            Value::Status(code, msg) => serde_json::json!({ "status": code, "message": &**msg }),
            Value::Closure(_) | Value::Func(_) => Json::String("<function>".into()),
            Value::Task(_) => Json::String("<task>".into()),
            Value::Native(_) => Json::String("<object>".into()),
        }
    }
}

fn tensor_json(shape: &[usize], data: &[f64], single: bool) -> Json {
    match shape.split_first() {
        None => {
            let x = data[0];
            // f32 values print with their shortest decimal form, not widened f64 noise.
            let x = if single {
                format!("{}", x as f32).parse().unwrap_or(x)
            } else {
                x
            };
            Number::from_f64(x).map_or(Json::Null, Json::Number)
        }
        Some((&n, rest)) => {
            let chunk: usize = rest.iter().product();
            Json::Array(
                (0..n)
                    .map(|i| tensor_json(rest, &data[i * chunk..(i + 1) * chunk], single))
                    .collect(),
            )
        }
    }
}

impl Value {
    /// The text of the values that are not data: tensors, tables, functions, services.
    pub(crate) fn fallback_text(&self) -> String {
        match self {
            Value::Tensor(t) => format!("Tensor{:?}", t.shape),
            Value::Table(t) => format!("Table[{} rows]", t.rows()),
            Value::LazyTable(t) => format!("Table[{} stream]", t.schema),
            Value::Frame(t) => format!(
                "Frame[{} columns, {} rows]",
                t.batch().map(|b| b.num_columns()).unwrap_or(0),
                t.rows()
            ),
            Value::Status(code, msg) => format!("{code}: {msg}"),
            Value::Closure(_) => "<function>".to_string(),
            Value::Task(_) => "<task>".to_string(),
            Value::Func(name) => format!("<fn {name}>"),
            Value::Native(Native::Bytes(b)) => format!("Bytes({})", b.len()),
            Value::Native(Native::Duration(s)) => format!("Duration({s}s)"),
            Value::Native(Native::Json(j)) => j.to_string(),
            Value::Native(Native::Features(f)) => {
                format!(
                    "Features({} columns -> {} values)",
                    f.numeric.len() + f.categorical.len(),
                    f.width()
                )
            }
            Value::Native(Native::Sparse(m)) => {
                format!("Sparse({} x {}, {} non-zero)", m.rows, m.cols, m.data.len())
            }
            Value::Native(Native::HttpResponse(r)) => {
                format!("HttpResponse({}, {} bytes)", r.status, r.body.len())
            }
            Value::Native(_) => "<object>".to_string(),
            other => other.to_string(),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::show::show(
            self,
            None,
            &crate::show::TypeEnv::default(),
            false,
        ))
    }
}

/// Converts request JSON into a runtime value of static type `ty`.
pub fn from_json(
    ty: &Ty,
    json: &Json,
    structs: &HashMap<String, Vec<(String, Ty)>>,
    enums: &HashMap<String, Vec<(String, Vec<Ty>)>>,
) -> Result<Value, String> {
    let bad = |what: &str| format!("expected {what}, found {json}");
    match ty {
        // `std.json.Value` takes any JSON as it is.
        Ty::Named(n) if n == "Value" || n == "std::json::Value" => {
            Ok(Value::Native(Native::Json(Arc::new(json.clone()))))
        }
        Ty::Prim(Prim::Bool) => json.as_bool().map(Value::Bool).ok_or_else(|| bad("bool")),
        Ty::Prim(p) if p.is_text() => json.as_str().map(Value::str).ok_or_else(|| bad(p.name())),
        Ty::Prim(p) if p.is_float() => json
            .as_f64()
            .map(Value::Float)
            .ok_or_else(|| bad("a number")),
        Ty::Prim(_) => json
            .as_i64()
            .map(Value::Int)
            .ok_or_else(|| bad("an integer")),
        Ty::Vec(inner) => {
            let items = json.as_array().ok_or_else(|| bad("an array"))?;
            items
                .iter()
                .map(|j| from_json(inner, j, structs, enums))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::vec)
        }
        Ty::Tensor { elem, shape } => {
            let mut dims = Vec::new();
            let mut data = Vec::new();
            flatten(json, shape.len(), 0, &mut dims, &mut data)?;
            let array: arrow::array::ArrayRef = match &**elem {
                Ty::Prim(Prim::F64) => Arc::new(arrow::array::Float64Array::from(data)),
                Ty::Prim(Prim::I32) => Arc::new(arrow::array::Int32Array::from(
                    data.iter().map(|x| *x as i32).collect::<Vec<_>>(),
                )),
                Ty::Prim(Prim::I64) => Arc::new(arrow::array::Int64Array::from(
                    data.iter().map(|x| *x as i64).collect::<Vec<_>>(),
                )),
                Ty::Prim(Prim::F16 | Prim::BF16) => {
                    return Err("half-precision tensors are made with to_f16/to_bf16".into());
                }
                _ => Arc::new(arrow::array::Float32Array::from(
                    data.iter().map(|x| *x as f32).collect::<Vec<_>>(),
                )),
            };
            TensorVal::from_array(dims, array)
                .map(|t| Value::Tensor(Arc::new(t)))
                .map_err(|e| e.message)
        }
        Ty::Table(name) => {
            let fields = structs
                .get(name)
                .ok_or_else(|| format!("unknown type `{name}`"))?;
            let items = json.as_array().ok_or_else(|| bad("an array of rows"))?;
            let rows = items
                .iter()
                .map(|j| from_json(&Ty::Struct(name.clone()), j, structs, enums))
                .collect::<Result<Vec<_>, _>>()?;
            crate::table::rows_to_batch(fields, &rows)
                .map(|batch| Value::Table(Arc::new(TableVal::new(name.clone(), batch))))
                .map_err(|e| e.message)
        }
        Ty::Struct(name) => {
            let fields = structs
                .get(name)
                .ok_or_else(|| format!("unknown type `{name}`"))?;
            let obj = json.as_object().ok_or_else(|| bad("an object"))?;
            let mut out = Vec::new();
            for (fname, fty) in fields {
                // A field typed `T?` may be left out, as in the body of a request: it is `None`.
                let v = match obj.get(fname) {
                    Some(v) => v,
                    None if matches!(fty, Ty::Option(_)) => {
                        out.push((fname.clone(), Value::none()));
                        continue;
                    }
                    None => return Err(format!("missing field `{fname}`")),
                };
                out.push((
                    fname.clone(),
                    from_json(fty, v, structs, enums).map_err(|e| format!("{fname}: {e}"))?,
                ));
            }
            Ok(Value::Struct(Arc::new(StructVal {
                name: name.clone(),
                fields: out,
            })))
        }
        Ty::Tuple(parts) => {
            let items = json.as_array().ok_or_else(|| bad("an array"))?;
            if items.len() != parts.len() {
                return Err(format!(
                    "expected {} values in a tuple, found {}",
                    parts.len(),
                    items.len()
                ));
            }
            parts
                .iter()
                .zip(items)
                .map(|(t, j)| from_json(t, j, structs, enums))
                .collect::<Result<Vec<_>, _>>()
                .map(|v| Value::Tuple(Arc::new(v)))
        }
        Ty::Option(inner) => {
            if json.is_null() {
                Ok(Value::none())
            } else {
                from_json(inner, json, structs, enums).map(Value::some)
            }
        }
        Ty::Map(key_ty, value_ty) => {
            let obj = json.as_object().ok_or_else(|| bad("an object"))?;
            let mut entries = Vec::with_capacity(obj.len());
            for (k, v) in obj {
                let key = match &**key_ty {
                    Ty::Prim(Prim::Str) => MapKey::Str(k.as_str().into()),
                    Ty::Prim(Prim::Bool) => {
                        MapKey::Bool(k.parse().map_err(|_| format!("`{k}` is not a bool key"))?)
                    }
                    Ty::Prim(_) => MapKey::Int(
                        k.parse()
                            .map_err(|_| format!("`{k}` is not an integer key"))?,
                    ),
                    Ty::Enum(name) => {
                        let at = enums
                            .get(name)
                            .and_then(|vs| vs.iter().position(|(v, f)| v == k && f.is_empty()));
                        let Some(at) = at else {
                            return Err(format!(
                                "`{k}` is not a variant of `{name}` without values"
                            ));
                        };
                        MapKey::Variant(name.as_str().into(), at as u32, k.as_str().into())
                    }
                    _ => MapKey::Str(k.as_str().into()),
                };
                entries.push((
                    key,
                    from_json(value_ty, v, structs, enums).map_err(|e| format!("{k}: {e}"))?,
                ));
            }
            Ok(Value::map(entries))
        }
        Ty::Enum(name) => {
            let variants = enums
                .get(name)
                .ok_or_else(|| format!("unknown enum `{name}`"))?;
            // A unit variant is its name; one with values is `{"Variant": value}` (one value) or
            // `{"Variant": [values..]}` (several).
            let (variant, payload) = match json {
                Json::String(s) => (s.as_str(), None),
                Json::Object(o) if o.len() == 1 => {
                    let (k, v) = o.iter().next().expect("one entry");
                    (k.as_str(), Some(v))
                }
                _ => return Err(bad("a variant name or a single-key object")),
            };
            let (_, tys) = variants
                .iter()
                .find(|(n, _)| n == variant)
                .ok_or_else(|| format!("`{name}` has no variant `{variant}`"))?;
            let values: Vec<&Json> = match (tys.len(), payload) {
                (0, None) => Vec::new(),
                (1, Some(v)) => vec![v],
                (n, Some(Json::Array(items))) if items.len() == n && n > 1 => {
                    items.iter().collect()
                }
                _ => return Err(format!("`{name}.{variant}` needs {} value(s)", tys.len())),
            };
            let fields = tys
                .iter()
                .zip(values)
                .map(|(t, j)| from_json(t, j, structs, enums))
                .collect::<Result<Vec<_>, _>>()?;
            let index = variants.iter().position(|(n, _)| n == variant).unwrap_or(0);
            Ok(Value::Enum(Arc::new(EnumVal {
                name: name.clone().into(),
                variant: variant.to_string().into(),
                index: index as u32,
                fields: fields.into(),
            })))
        }
        _ => Ok(generic_from_json(json)),
    }
}

fn flatten(
    json: &Json,
    rank: usize,
    depth: usize,
    dims: &mut Vec<usize>,
    data: &mut Vec<f64>,
) -> Result<(), String> {
    if depth == rank {
        let x = json
            .as_f64()
            .ok_or_else(|| format!("expected a number, found {json}"))?;
        data.push(x);
        return Ok(());
    }
    let items = json
        .as_array()
        .ok_or_else(|| format!("expected an array, found {json}"))?;
    if dims.len() == depth {
        dims.push(items.len());
    } else if dims[depth] != items.len() {
        return Err("tensor rows have different lengths".into());
    }
    items
        .iter()
        .try_for_each(|j| flatten(j, rank, depth + 1, dims, data))
}

pub(crate) fn generic_from_json(json: &Json) -> Value {
    match json {
        Json::Null => Value::Unit,
        Json::Bool(b) => Value::Bool(*b),
        Json::Number(n) => n
            .as_i64()
            .map_or_else(|| Value::Float(n.as_f64().unwrap_or(f64::NAN)), Value::Int),
        Json::String(s) => Value::str(s.as_str()),
        Json::Array(a) => Value::vec(a.iter().map(generic_from_json).collect()),
        Json::Object(o) => Value::Struct(Arc::new(StructVal {
            name: "Object".into(),
            fields: o
                .iter()
                .map(|(k, v)| (k.clone(), generic_from_json(v)))
                .collect(),
        })),
    }
}

#[cfg(test)]
mod generator_tests {
    use super::GeneratorVal;

    /// The numbers of a seed are part of what a program prints, so they are fixed here. The values come from
    /// a separate implementation of the same algorithm (xoshiro256** over splitmix64), and the first one of
    /// the seed 0 is the one the authors of xoshiro give.
    #[test]
    fn a_seed_gives_the_same_numbers_in_every_release() {
        let draw = |seed| {
            let g = GeneratorVal::new(seed);
            [g.next_u64(), g.next_u64(), g.next_u64()]
        };
        assert_eq!(
            draw(0),
            [
                11091344671253066420,
                13793997310169335082,
                1900383378846508768
            ]
        );
        assert_eq!(
            draw(42),
            [
                1546998764402558742,
                6990951692964543102,
                12544586762248559009
            ]
        );
        assert_eq!(
            draw(-1),
            [
                10328197420357168392,
                14156678507024973869,
                9357971779955476126
            ]
        );
        let g = GeneratorVal::new(42);
        assert_eq!(
            [g.float(), g.float(), g.float()],
            [0.08386297105988216, 0.3789802506626686, 0.6800434110281394]
        );
        let g = GeneratorVal::new(42);
        let dice: Vec<u64> = (0..10).map(|_| g.below(6) + 1).collect();
        assert_eq!(dice, [1, 3, 5, 6, 6, 5, 5, 6, 5, 4]);
    }

    #[test]
    fn a_number_below_n_is_in_range_and_even() {
        let g = GeneratorVal::new(9);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            let x = g.below(7);
            assert!(x < 7);
            counts[x as usize] += 1;
        }
        // 10,000 expected for each; a bias of the kind that `% n` gives for a small n would not show, but a
        // broken range or a stuck generator would.
        assert!(
            counts.iter().all(|c| (9_300..10_700).contains(c)),
            "{counts:?}"
        );
        assert_eq!(GeneratorVal::new(1).below(1), 0);
        let g = GeneratorVal::new(5);
        assert_eq!(g.below(0), GeneratorVal::new(5).next_u64());
    }
}

#[cfg(test)]
mod set_tests {
    use super::{Arc, EnumVal, MapKey, SetVal, StructVal, Value};

    fn set_of(keys: &[MapKey], hash: bool) -> SetVal {
        let set = SetVal::default();
        set.insert_all(keys.iter().cloned());
        if hash {
            set.force_hash();
        }
        set
    }

    #[test]
    fn dense_and_hash_hold_the_same_keys_in_the_same_order() {
        let keys = (0..500).map(MapKey::Int).collect::<Vec<_>>();
        let dense = set_of(&keys, false);
        let hash = set_of(&keys, true);
        assert_eq!(dense.items(), hash.items());
        assert_eq!(dense.len(), hash.len());
        assert!(!dense.is_empty());
        for i in -2..503 {
            let key = MapKey::Int(i);
            assert_eq!(dense.contains(&key), hash.contains(&key), "key {i}");
        }
        let empty = SetVal::default();
        assert!(empty.is_empty());
        assert!(empty.items().is_empty());
    }

    #[test]
    fn dense_and_hash_algebra_agrees() {
        let a = (0..40).map(MapKey::Int).collect::<Vec<_>>();
        let b = (20..60).map(MapKey::Int).collect::<Vec<_>>();
        for hash in [false, true] {
            let (x, y) = (set_of(&a, hash), set_of(&b, hash));
            let u = x.union(&y);
            let i = x.intersection(&y);
            let d = x.difference(&y);
            assert_eq!(u.items(), (0..60).map(MapKey::Int).collect::<Vec<_>>());
            assert_eq!(i.items(), (20..40).map(MapKey::Int).collect::<Vec<_>>());
            assert_eq!(d.items(), (0..20).map(MapKey::Int).collect::<Vec<_>>());
            assert!(i.is_subset(&x));
            assert!(!u.is_subset(&x));
            // Sets share their storage: changing one after algebra leaves the result alone.
            x.remove(&MapKey::Int(0));
            assert_eq!(d.len(), 20);
            assert_eq!(x.len(), 39);
        }
    }

    #[test]
    fn composite_keys_and_out_of_range_ints_take_the_hash_path() {
        let pair = Value::Tuple(Arc::new(vec![Value::Int(1), Value::str("a")]));
        let key = MapKey::from_value(&pair).unwrap();
        let struct_val = Value::Struct(Arc::new(StructVal {
            name: "Pair".into(),
            fields: vec![("a".into(), Value::Int(2)), ("b".into(), Value::Bool(true))],
        }));
        let struct_key = MapKey::from_value(&struct_val).unwrap();
        let variant = Value::Enum(Arc::new(EnumVal {
            name: "Color".into(),
            variant: "Green".into(),
            index: 1,
            fields: Default::default(),
        }));
        let variant_key = MapKey::from_value(&variant).unwrap();
        let keys = vec![
            key.clone(),
            struct_key.clone(),
            variant_key.clone(),
            MapKey::Int(7),
            MapKey::Int(-1),
            MapKey::Int(1 << 30),
            MapKey::Int(7),
        ];
        let dense_then_migrated = SetVal::default();
        // Start dense, then force a migration with a non-Int key.
        dense_then_migrated.insert(MapKey::Int(7));
        dense_then_migrated.insert(MapKey::Int(1 << 30));
        dense_then_migrated.insert(key.clone());
        dense_then_migrated.insert(struct_key.clone());
        dense_then_migrated.insert(variant_key.clone());
        dense_then_migrated.insert(MapKey::Int(-1));
        let hash = set_of(&keys, true);
        assert_eq!(dense_then_migrated.items(), hash.items());
        for k in &keys {
            assert_eq!(dense_then_migrated.contains(k), hash.contains(k));
        }
        assert!(!dense_then_migrated.contains(&MapKey::Int(8)));
    }

    #[test]
    fn value_inserts_take_the_same_path_as_keys() {
        let values = (0..100).map(Value::Int).collect::<Vec<_>>();
        let direct = SetVal::default();
        direct.insert_values(&values).unwrap();
        let keys = (0..100).map(MapKey::Int).collect::<Vec<_>>();
        let via_key = set_of(&keys, false);
        assert_eq!(direct.items(), via_key.items());
        assert_eq!(direct.count_values(&values).unwrap(), 100);
        assert!(direct.contains_values(&values).unwrap().iter().all(|b| *b));
        assert!(direct.contains_value(&Value::Int(7)).unwrap());
        assert!(!direct.contains_value(&Value::str("x")).unwrap());
    }
}
