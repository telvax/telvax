//! Telvax runtime: a tree-walking interpreter over the typed HIR plus the std implementations.

// wgpu's types nest deeply enough that proving `Send` for the GPU handle overflows the default
// limit (a warning today, a hard error in a future compiler).
#![cfg_attr(feature = "gpu", recursion_limit = "256")]

mod accum;
pub mod alloc_count;
mod autograd;
mod bytes;
mod caps;
#[cfg(feature = "tables")]
mod cfa;
pub mod checkpoint;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod data;
pub mod debug;
#[cfg(any(feature = "gpu", feature = "cuda"))]
pub mod device_tensor;
pub mod eval;
mod f64_expr;
#[cfg(feature = "tables")]
mod feature_sql;
#[cfg(feature = "flight")]
mod flight;
mod gbdt;
#[cfg(feature = "live")]
mod gcp;
#[cfg(feature = "gpu")]
pub mod gpu;
mod image;
mod interp;
pub mod lora;
mod metrics;
mod ml;
mod model;
pub mod native_alloc;
mod native_stats;
#[cfg(feature = "live")]
pub mod native_std;
pub mod native_table;
mod nn;
mod onnx;
pub mod optim;
#[cfg(feature = "live")]
mod docker;
#[cfg(feature = "live")]
mod gcp;
#[cfg(feature = "live")]
mod terraform;
mod optim_v2;
mod plot;
pub mod profile;
pub mod quantization;
pub mod rich;
mod safetensors_hf;
#[cfg(feature = "live")]
mod services;
#[cfg(feature = "live")]
pub mod native_std;
#[cfg(feature = "live")]
mod sqlite;
mod sgd;
mod show;
mod sort_native;
#[cfg(feature = "tables")]
mod cfa;
#[cfg(feature = "tables")]
mod sql_udf;
mod sparse;
#[cfg(feature = "tables")]
mod sql_udf;
#[cfg(feature = "live")]
mod sqlite;
mod std_impl;
mod table;
mod tensor;
pub mod trace;
pub mod transformer;
mod value;
mod vec_kernel;
mod vecstore;

pub use caps::{Capability, Caps};
#[cfg(any(feature = "gpu", feature = "cuda"))]
pub use device_tensor::{DeviceKind, DeviceTensor};
pub use interp::{
    DEFAULT_MAX_DEPTH, Device, EndpointError, EndpointReply, Executor, Interp, Parameter,
    RuntimeError,
};
pub use std_impl::{counters, embed_text, gauges, set_embedded_files, set_log, set_program_args};
pub use table::{infer_schema, schema_source, set_lazy_byte_budget};
pub use value::{
    Db, EnumVal, EventSink, Forward, GeneratorVal, HalfKind, MapKey, MapVal, Native, NextFn, Query,
    RequestInfo, ResponseVal, SetVal, StructVal, TableVal, TaskVal, TensorVal, UploadInfo, Value,
    VecVal,
};
