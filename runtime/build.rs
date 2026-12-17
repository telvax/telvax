fn main() {
    // The target triple the capability directory is named after (`tvpm install onnx-runtime`
    // installs under `~/.telvax/caps/<target>/`). Cargo only sets TARGET for build scripts.
    println!(
        "cargo:rustc-env=TELVAX_TARGET={}",
        std::env::var("TARGET").expect("cargo sets TARGET for build scripts")
    );
}
