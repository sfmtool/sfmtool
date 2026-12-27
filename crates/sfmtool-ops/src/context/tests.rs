// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What one run reads, and the SIFT index as a resource, on ops defined
//! here, which have no port and report which resources their run was
//! handed.

use std::sync::LazyLock;

use sfmtool_core::bench::{SiftIndexRows, SiftIndexSource};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::features::kdforest::{
    ImageKeypoints, KdForestParams, KdForestU8, KdfOpenOptions, KdfWriteOptions, LazyKdForestU8,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

use super::*;
use crate::object::{ObjectValue, OutputValue};
use crate::op::{Op, OpMeta};
use crate::port::{check_count, Inputs, Outputs, Port};
use crate::text::{OpText, VersionLabel};
use crate::{registry, DynOp};

/// Which sources of a test op's run are switched on.
#[derive(Debug, Clone, PartialEq, Params)]
struct SourcesOptions {
    /// Read the photographs.
    photographs: bool,
    /// Read the SIFT index.
    sift_index: bool,
}

impl Default for SourcesOptions {
    fn default() -> Self {
        Self {
            photographs: true,
            sift_index: true,
        }
    }
}

/// What a test op's run was handed.
#[derive(Debug, Clone, PartialEq, Values)]
struct Handed {
    /// Whether it was handed photographs.
    photographs: bool,
    /// `"none"` for no index resource, or `"present"`, `"not_built"` or
    /// `"no_features"` for the one it was handed.
    sift_index: String,
    /// The descriptors of the index it was handed, zero without one.
    descriptors: usize,
    /// The images whose keypoints it was handed, zero without an index.
    keypoint_images: usize,
    /// The workspace of the cache in the context it was handed.
    workspace: String,
}

/// The workspace of [`cache`].
const WORKSPACE: &str = "a workspace";

/// A cache of the workspace `workspace_dir` that holds no photograph.
fn cache_at(workspace_dir: &str) -> WorkspaceCache {
    WorkspaceCache::with_photographs(workspace_dir.as_ref(), Vec::new())
}

/// The cache of the contexts here.
fn cache() -> &'static WorkspaceCache {
    static CACHE: LazyLock<WorkspaceCache> = LazyLock::new(|| cache_at(WORKSPACE));
    &CACHE
}

impl Handed {
    fn of(photographs: Option<Photographs<'_>>, sift_index: Option<SiftIndex<'_>>) -> Self {
        let (state, descriptors, keypoint_images) = match sift_index {
            None => ("none", 0, 0),
            Some(SiftIndex::Present(index)) => {
                ("present", index.forest.len(), index.keypoints.len())
            }
            Some(SiftIndex::Absent(SiftIndexAbsent::NotBuilt)) => ("not_built", 0, 0),
            Some(SiftIndex::Absent(SiftIndexAbsent::NoFeatures)) => ("no_features", 0, 0),
            Some(SiftIndex::Absent(SiftIndexAbsent::NotWritable)) => ("not_writable", 0, 0),
        };
        Self {
            photographs: photographs.is_some(),
            sift_index: state.to_string(),
            descriptors,
            keypoint_images,
            workspace: WORKSPACE.to_string(),
        }
    }
}

/// The ports of an op that has none.
struct NoPorts;

impl Inputs for NoPorts {
    const PORTS: &'static [Port] = &[];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(<Self as Inputs>::PORTS, objects).map(|()| NoPorts)
    }
}

impl Outputs for NoPorts {
    const PORTS: &'static [Port] = &[];

    fn into_values(self) -> Vec<OutputValue> {
        Vec::new()
    }
}

/// The reads that name what `params` has switched on.
fn switched_on(params: &SourcesOptions) -> OpReads {
    OpReads {
        photographs: params.photographs.then_some(PhotographScope::All),
        sift_index: params.sift_index,
    }
}

/// An op `$name` with no port, whose resources are `$resources`, whose run
/// says it reads the sources its params have switched on, and whose values
/// are what `$handed` makes of its resources.
macro_rules! sources_op {
    ($name:ident, $id:literal, $resources:ty, $handed:expr) => {
        struct $name;

        impl Op for $name {
            const ID: &'static str = $id;
            type Params = SourcesOptions;
            type Inputs = NoPorts;
            type Outputs = NoPorts;
            type Values = Handed;
            type Resources<'a> = $resources;

            fn meta() -> OpMeta {
                OpMeta {
                    title: $id,
                    doc: "",
                    good_for: "",
                }
            }

            fn check_params(_params: &SourcesOptions) -> Result<(), OpError> {
                Ok(())
            }

            fn check_inputs(_inputs: &NoPorts, _params: &SourcesOptions) -> Result<(), OpError> {
                Ok(())
            }

            fn run_reads(params: &SourcesOptions) -> OpReads {
                switched_on(params)
            }

            fn run(
                _inputs: NoPorts,
                _params: &SourcesOptions,
                resources: Self::Resources<'_>,
                ctx: &OpContext<'_>,
                _progress: &Progress<'_>,
            ) -> Result<(NoPorts, Handed), OpError> {
                let handed: fn(Self::Resources<'_>) -> Handed = $handed;
                let workspace = ctx.cache.workspace_dir().display().to_string();
                Ok((
                    NoPorts,
                    Handed {
                        workspace,
                        ..handed(resources)
                    },
                ))
            }

            fn text(_params: &SourcesOptions, _values: &Handed) -> OpText {
                OpText {
                    label: VersionLabel::around("Ran on", ""),
                    outcome: String::new(),
                }
            }
        }
    };
}

// Both sources can be done without.
sources_op!(
    TwoSources,
    "two_sources",
    (Option<AllPhotographs<'a>>, Option<SiftIndex<'a>>),
    |(photographs, sift_index)| Handed::of(photographs.map(|p| p.0), sift_index)
);

// The type holds the photographs in every run, whatever the run says.
sources_op!(
    AlwaysPhotographs,
    "always_photographs",
    (AllPhotographs<'a>, Option<SiftIndex<'a>>),
    |(photographs, sift_index)| Handed::of(Some(photographs.0), sift_index)
);

// The type declares nothing, and the run says it reads both.
sources_op!(Nothing, "nothing", (), |()| Handed::of(None, None));

const ALL_PHOTOGRAPHS: OpReads = OpReads {
    photographs: Some(PhotographScope::All),
    sift_index: false,
};
const SIFT_INDEX: OpReads = OpReads {
    photographs: None,
    sift_index: true,
};
const BOTH: OpReads = OpReads {
    photographs: Some(PhotographScope::All),
    sift_index: true,
};

fn params(photographs: bool, sift_index: bool) -> Value {
    json!({ "photographs": photographs, "sift_index": sift_index })
}

/// Runs `op` at `params` on `ctx` and reads its values.
fn handed(op: &dyn DynOp, params: &Value, ctx: &OpContext<'_>) -> Result<Handed, OpError> {
    let run = op.run(&[], params, ctx, &Progress::none())?;
    let values = &run.values;
    Ok(Handed {
        photographs: values["photographs"].as_bool().expect("a bool"),
        sift_index: values["sift_index"].as_str().expect("a string").to_string(),
        descriptors: values["descriptors"].as_u64().expect("a count") as usize,
        keypoint_images: values["keypoint_images"].as_u64().expect("a count") as usize,
        workspace: values["workspace"].as_str().expect("a string").to_string(),
    })
}

fn missing(resource: Resource) -> OpError {
    OpError::MissingResource { resource }
}

/// A SIFT index of three descriptors, written under `dir` and opened.
fn small_index(dir: &std::path::Path) -> LazyKdForestU8 {
    let descriptors: Vec<u8> = vec![0, 0, 0, 0, 10, 10, 10, 10, 0, 1, 0, 1];
    let forest = KdForestU8::build(
        &descriptors,
        3,
        4,
        KdForestParams::balanced(),
        &Progress::none(),
    )
    .expect("three points of four values");
    let path = dir.join("small-sift-index.kdf");
    forest
        .write_kdf(&path, None, &KdfWriteOptions::default(), &Progress::none())
        .expect("the index is written");
    LazyKdForestU8::open(&path, KdfOpenOptions::default()).expect("the index opens")
}

/// With no override, a run reads what its type declares: every registered
/// op, at its defaults. An op that overrides `run_reads` reads what its
/// settings switch on.
#[test]
fn a_run_reads_what_its_type_declares_unless_the_op_names_less() {
    for op in registry::OPS {
        assert_eq!(op.run_reads(&json!({})), Ok(op.reads()), "{}", op.id());
    }
    assert_eq!(DynOp::reads(&TwoSources), BOTH);
    for (photographs, sift_index, reads) in [
        (true, true, BOTH),
        (true, false, ALL_PHOTOGRAPHS),
        (false, true, SIFT_INDEX),
        (false, false, OpReads::NONE),
    ] {
        let params = params(photographs, sift_index);
        assert_eq!(DynOp::run_reads(&TwoSources, &params), Ok(reads));
    }
    // Params that do not parse are refused.
    let refused = DynOp::run_reads(&TwoSources, &json!({ "photographs": 1 }));
    assert!(matches!(refused, Err(OpError::Params(_))), "{refused:?}");
}

/// A run needs in its context what it reads and no more: a resource its
/// settings switch off can be absent, and one they switch on is refused by
/// name when it is.
#[test]
fn a_run_is_refused_only_for_a_resource_it_reads() {
    let pool = RegionPool::for_kernel_call();
    let photographs = Photographs {
        images: &[],
        pool: &pool,
    };
    let not_built = SiftIndex::Absent(SiftIndexAbsent::NotBuilt);
    let empty = OpContext::new(cache());
    let with_photographs = OpContext::new(cache()).with_photographs(photographs);
    let with_index = OpContext::new(cache()).with_sift_index(not_built);
    let run = |photographs, sift_index, ctx: &OpContext<'_>| {
        handed(&TwoSources, &params(photographs, sift_index), ctx)
    };

    // Nothing switched on: nothing is needed.
    let nothing = Handed::of(None, None);
    assert_eq!(run(false, false, &empty), Ok(nothing.clone()));
    // One switched on: the other can be absent.
    let only_photographs = Handed::of(Some(photographs), None);
    assert_eq!(
        run(true, false, &with_photographs),
        Ok(only_photographs.clone())
    );
    let only_index = Handed::of(None, Some(not_built));
    assert_eq!(run(false, true, &with_index), Ok(only_index.clone()));
    // A resource switched on and absent is refused by name.
    let no_photographs = missing(Resource::Photographs);
    assert_eq!(run(true, false, &empty), Err(no_photographs.clone()));
    assert_eq!(run(true, false, &with_index), Err(no_photographs.clone()));
    assert_eq!(run(true, true, &with_index), Err(no_photographs));
    let no_index = missing(Resource::SiftIndex);
    assert_eq!(run(false, true, &empty), Err(no_index.clone()));
    assert_eq!(run(false, true, &with_photographs), Err(no_index.clone()));
    assert_eq!(run(true, true, &with_photographs), Err(no_index.clone()));
    assert_eq!(
        no_index.to_string(),
        "the operation reads the SIFT index, and the run was given none"
    );
    // Each `with_` method keeps what the context held, in either order, and
    // a run is handed only what it reads of it.
    let both = [
        with_photographs.with_sift_index(not_built),
        with_index.with_photographs(photographs),
    ];
    for ctx in &both {
        assert_eq!(
            run(true, true, ctx),
            Ok(Handed::of(Some(photographs), Some(not_built)))
        );
        assert_eq!(run(true, false, ctx), Ok(only_photographs.clone()));
        assert_eq!(run(false, true, ctx), Ok(only_index.clone()));
        assert_eq!(run(false, false, ctx), Ok(nothing.clone()));
    }
}

/// An op that reads the index is handed what the surface found: the open
/// index with the keypoints, or why there is none. An absent index is not a
/// refusal.
#[test]
fn an_op_receives_the_sift_index_or_why_it_is_absent() {
    let dir = tempfile::TempDir::new().expect("a temporary directory");
    let forest = small_index(dir.path());
    let rows = SiftIndexRows::in_order(&forest);
    let keypoints = vec![ImageKeypoints::default(); 2];
    let run = |sift_index| {
        let ctx = OpContext::new(cache()).with_sift_index(sift_index);
        handed(&TwoSources, &params(false, true), &ctx).expect("the run has what it reads")
    };

    let present = run(SiftIndex::Present(SiftIndexSource {
        forest: &forest,
        rows: &rows,
        keypoints: &keypoints,
    }));
    assert_eq!(present.sift_index, "present");
    assert_eq!(present.descriptors, 3);
    assert_eq!(present.keypoint_images, 2);
    let not_built = run(SiftIndex::Absent(SiftIndexAbsent::NotBuilt));
    assert_eq!(not_built.sift_index, "not_built");
    let no_features = run(SiftIndex::Absent(SiftIndexAbsent::NoFeatures));
    assert_eq!(no_features.sift_index, "no_features");

    // The type that holds the index in every run declares it, and takes an
    // absent one too.
    assert_eq!(<SiftIndex<'_> as Resources<'_>>::READS, SIFT_INDEX);
    let ctx =
        OpContext::new(cache()).with_sift_index(SiftIndex::Absent(SiftIndexAbsent::NoFeatures));
    assert!(matches!(
        SiftIndex::from_context(&ctx),
        Ok(SiftIndex::Absent(SiftIndexAbsent::NoFeatures))
    ));
    assert_eq!(
        SiftIndex::from_context(&OpContext::new(cache())).err(),
        Some(missing(Resource::SiftIndex))
    );
}

/// The photographs of the images that points observe, a scope no registered op
/// declares.
struct ObservedPhotographs;

impl<'a> Resources<'a> for ObservedPhotographs {
    const READS: OpReads = OpReads {
        photographs: Some(PhotographScope::Observed),
        sift_index: false,
    };

    fn from_context(ctx: &OpContext<'a>) -> Result<Self, OpError> {
        photographs(ctx).map(|_| Self)
    }
}

/// What a run says it reads chooses only among the resources its type holds
/// in an `Option`: it cannot name a resource the type does not declare, and
/// it cannot leave out one the type holds in every run.
#[test]
fn what_a_run_says_it_reads_cannot_widen_the_declaration() {
    // The type declares nothing; the run says it reads both.
    assert_eq!(DynOp::reads(&Nothing), OpReads::NONE);
    assert_eq!(
        DynOp::run_reads(&Nothing, &params(true, true)),
        Ok(OpReads::NONE)
    );
    assert_eq!(
        handed(&Nothing, &params(true, true), &OpContext::new(cache())),
        Ok(Handed::of(None, None))
    );

    // The type holds the photographs in every run; the run says it reads
    // none. It reads them, so a surface is told to prepare them, and the
    // run is refused without them.
    assert_eq!(DynOp::reads(&AlwaysPhotographs), BOTH);
    assert_eq!(
        DynOp::run_reads(&AlwaysPhotographs, &params(false, false)),
        Ok(ALL_PHOTOGRAPHS)
    );
    assert_eq!(
        handed(
            &AlwaysPhotographs,
            &params(false, false),
            &OpContext::new(cache())
        ),
        Err(missing(Resource::Photographs))
    );
    let pool = RegionPool::for_kernel_call();
    let photographs = Photographs {
        images: &[],
        pool: &pool,
    };
    let ctx = OpContext::new(cache()).with_photographs(photographs);
    assert_eq!(
        handed(&AlwaysPhotographs, &params(false, false), &ctx),
        Ok(Handed::of(Some(photographs), None))
    );

    // A scope is the type's: a run that names the photographs at another
    // scope reads them at the declared one.
    type Observed = Option<ObservedPhotographs>;
    assert_eq!(
        Observed::narrow(ALL_PHOTOGRAPHS).photographs,
        Some(PhotographScope::Observed)
    );
    assert_eq!(Observed::narrow(SIFT_INDEX), OpReads::NONE);

    // A pair declares what either member declares, with the wider scope of
    // photographs.
    type Pair<'a> = (ObservedPhotographs, Option<AllPhotographs<'a>>);
    assert_eq!(Pair::READS, ALL_PHOTOGRAPHS);
    assert_eq!(
        <(SiftIndex<'_>, ObservedPhotographs)>::READS,
        OpReads {
            photographs: Some(PhotographScope::Observed),
            sift_index: true,
        }
    );
}

/// A run is handed the caller's cache, whether or not it reads a resource, and
/// adding a resource to a context keeps its cache.
#[test]
fn a_run_receives_the_cache_of_its_context() {
    let other = cache_at("another workspace");
    let ctx = OpContext::new(&other).with_sift_index(SiftIndex::Absent(SiftIndexAbsent::NotBuilt));
    for sift_index in [false, true] {
        let run = handed(&TwoSources, &params(false, sift_index), &ctx).expect("it runs");
        assert_eq!(run.workspace, "another workspace");
    }
}
