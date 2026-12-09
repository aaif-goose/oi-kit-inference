//! Without the `generate-bindings` feature this build script does nothing and
//! the crate uses the checked-in files in `src/bindings`.
//!
//! With the feature, it regenerates every bindings module into `OUT_DIR`
//! from the headers under `$ROCM_PATH/include` (default `/opt/rocm`).
//! `scripts/regenerate-bindings.sh` copies them back into `src/bindings`.

#[cfg(feature = "generate-bindings")]
mod generate {
    use std::path::{Path, PathBuf};

    /// HIP runtime functions. Every entry must be exported by
    /// `libamdhip64.so.7` of ROCm 7.14 and later; the versioned
    /// `hipGetDevicePropertiesR0600` is the symbol behind the header's inline
    /// `hipGetDeviceProperties`.
    const HIP: &[&str] = &[
        "hipGetErrorName",
        "hipGetErrorString",
        "hipRuntimeGetVersion",
        "hipDriverGetVersion",
        "hipGetDeviceCount",
        "hipSetDevice",
        "hipGetDevice",
        "hipGetDevicePropertiesR0600",
        "hipDeviceGetAttribute",
        "hipDeviceSynchronize",
        "hipMemGetInfo",
        "hipMalloc",
        "hipFree",
        "hipHostMalloc",
        "hipHostFree",
        "hipMemcpyAsync",
        "hipMemsetD8Async",
        "hipStreamCreateWithFlags",
        "hipStreamDestroy",
        "hipStreamQuery",
        "hipStreamSynchronize",
        "hipStreamWaitEvent",
        "hipEventCreateWithFlags",
        "hipEventDestroy",
        "hipEventRecord",
        "hipEventQuery",
        "hipEventSynchronize",
        "hipEventElapsedTime",
        "hipModuleLoadData",
        "hipModuleUnload",
        "hipModuleGetFunction",
        "hipFuncGetAttribute",
        "hipModuleLaunchKernel",
    ];

    /// hipRTC functions (`libhiprtc.so.7`).
    const HIPRTC: &[&str] = &[
        "hiprtcGetErrorString",
        "hiprtcVersion",
        "hiprtcCreateProgram",
        "hiprtcDestroyProgram",
        "hiprtcCompileProgram",
        "hiprtcGetProgramLogSize",
        "hiprtcGetProgramLog",
        "hiprtcGetCodeSize",
        "hiprtcGetCode",
    ];

    /// hipBLASLt functions (`libhipblaslt.so.1`), restricted to the
    /// hipBLASLt 1.4.1 (ROCm 7.14) C API.
    const HIPBLASLT: &[&str] = &[
        "hipblasLtCreate",
        "hipblasLtDestroy",
        "hipblasLtGetVersion",
        "hipblasLtMatmulDescCreate",
        "hipblasLtMatmulDescDestroy",
        "hipblasLtMatmulDescSetAttribute",
        "hipblasLtMatrixLayoutCreate",
        "hipblasLtMatrixLayoutDestroy",
        "hipblasLtMatrixLayoutSetAttribute",
        "hipblasLtMatmulPreferenceCreate",
        "hipblasLtMatmulPreferenceDestroy",
        "hipblasLtMatmulPreferenceSetAttribute",
        "hipblasLtMatmulAlgoGetHeuristic",
        "hipblasLtMatmul",
    ];

    /// Preprocessor constants not reachable through a function signature.
    const VARS: &[&str] = &[
        "hipStreamDefault",
        "hipStreamNonBlocking",
        "hipEventDefault",
        "hipEventBlockingSync",
        "hipEventDisableTiming",
        "hipHostMallocDefault",
    ];

    /// Types named by the functions above, plus enums the wrapper passes as
    /// attribute values. The type module is generated without functions, so
    /// every type a signature mentions is listed here explicitly.
    const TYPES: &[&str] = &[
        "hipError_t",
        "hipDeviceAttribute_t",
        "hipDeviceProp_tR0600",
        "hipDeviceptr_t",
        "hipStream_t",
        "hipEvent_t",
        "hipModule_t",
        "hipFunction_t",
        "hipFunction_attribute",
        "hipMemcpyKind",
        "hiprtcResult",
        "hiprtcProgram",
        "hipDataType",
        "hipblasStatus_t",
        "hipblasOperation_t",
        "hipblasComputeType_t",
        "hipblasLtHandle_t",
        "hipblasLtMatmulDesc_t",
        "hipblasLtMatmulDescAttributes_t",
        "hipblasLtMatrixLayout_t",
        "hipblasLtMatrixLayoutAttribute_t",
        "hipblasLtMatmulPreference_t",
        "hipblasLtMatmulPreferenceAttributes_t",
        "hipblasLtMatmulAlgo_t",
        "hipblasLtMatmulHeuristicResult_t",
        "hipblasLtEpilogue_t",
    ];

    fn base(include: &Path) -> bindgen::Builder {
        bindgen::Builder::default()
            .header("wrapper.hpp")
            .clang_args([
                "-x",
                "c++",
                "-std=c++17",
                "-D__HIP_PLATFORM_AMD__",
                &format!("-I{}", include.display()),
            ])
            // C enums stay plain integers so unknown values from newer
            // libraries never become invalid Rust enum values.
            .default_enum_style(bindgen::EnumVariation::Consts)
            .prepend_enum_name(false)
            .layout_tests(false)
            .derive_default(true)
            .generate_comments(false)
            .formatter(bindgen::Formatter::Prettyplease)
    }

    fn all_functions() -> impl Iterator<Item = &'static str> {
        HIP.iter().chain(HIPRTC).chain(HIPBLASLT).copied()
    }

    pub fn run() {
        let rocm = std::env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into());
        let include = PathBuf::from(rocm).join("include");
        let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));

        let mut types = base(&include)
            .with_codegen_config(bindgen::CodegenConfig::TYPES | bindgen::CodegenConfig::VARS);
        for function in all_functions() {
            types = types.allowlist_function(format!("^{function}$"));
        }
        for var in VARS {
            types = types.allowlist_var(format!("^{var}$"));
        }
        for ty in TYPES {
            types = types.allowlist_type(format!("^{ty}$"));
        }
        types
            .generate()
            .expect("generate ROCm type bindings")
            .write_to_file(out.join("types.rs"))
            .expect("write types.rs");

        for (module, library, functions) in [
            ("hip", "Hip", HIP),
            ("hiprtc", "HipRtc", HIPRTC),
            ("hipblaslt", "HipBlasLt", HIPBLASLT),
        ] {
            let mut builder = base(&include)
                .with_codegen_config(bindgen::CodegenConfig::FUNCTIONS)
                .dynamic_library_name(library)
                .dynamic_link_require_all(true);
            for function in functions {
                builder = builder.allowlist_function(format!("^{function}$"));
            }
            builder
                .generate()
                .unwrap_or_else(|error| panic!("generate {module} bindings: {error}"))
                .write_to_file(out.join(format!("{module}.rs")))
                .unwrap_or_else(|error| panic!("write {module}.rs: {error}"));
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "generate-bindings")]
    {
        println!("cargo:rerun-if-changed=wrapper.hpp");
        println!("cargo:rerun-if-env-changed=ROCM_PATH");
        generate::run();
    }
}
