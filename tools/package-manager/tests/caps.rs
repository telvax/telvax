//! `tvpm` native capabilities, exercised end to end against a local registry fixture (no network).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TVPM: &str = env!("CARGO_BIN_EXE_tvpm");

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// A scratch copy of `fixtures/registry`, with its own capability install path.
struct Fixture {
    root: PathBuf,
    registry: PathBuf,
    cap_path: PathBuf,
    target: String,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!("tvpm-caps-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let registry = root.join("registry");
        let cap_path = root.join("caps-home");
        copy_tree(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/registry"),
            &registry,
        );
        Self {
            root,
            registry,
            cap_path,
            target: "x86_64-unknown-linux-gnu".to_string(),
        }
    }

    fn run(&self, args: &[&str]) -> Output {
        let reg = self.registry.to_str().unwrap();
        Command::new(TVPM)
            .current_dir(&self.root)
            .env("TELVAX_CAP_PATH", &self.cap_path)
            .env("TELVAX_TARGET", &self.target)
            .env_remove("TVPM_REGISTRY")
            .env_remove("TVPM_EXPECTED_ONNX_RUNTIME")
            .args(args)
            .arg("--registry")
            .arg(reg)
            .output()
            .unwrap()
    }

    fn artifact(&self) -> PathBuf {
        self.registry
            .join("caps/artifacts/libonnxruntime.so.1.32.0")
    }

    fn manifest(&self) -> PathBuf {
        self.registry.join("caps/onnx-runtime-1.32.0.toml")
    }

    fn installed_dir(&self) -> PathBuf {
        self.cap_path
            .join("x86_64-unknown-linux-gnu")
            .join("onnx-runtime-1.32.0")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[test]
fn install_lists_and_removes_a_capability() {
    let f = Fixture::new("install");
    let o = f.run(&["install", "onnx-runtime"]);
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(out.contains("onnx-runtime 1.32.0"), "{out}");
    let dir = f.installed_dir();
    assert!(out.contains(&dir.display().to_string()), "{out}");
    assert!(dir.join("libonnxruntime.so.1.32.0").is_file());
    assert!(dir.join(".tvpm-capability.json").is_file());
    assert_eq!(
        std::fs::read(dir.join("libonnxruntime.so.1.32.0")).unwrap(),
        std::fs::read(f.artifact()).unwrap()
    );

    // A second install is harmless and `caps` works outside any project.
    assert!(f.run(&["install", "onnx-runtime"]).status.success());
    let o = f.run(&["caps"]);
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(out.contains("onnx-runtime 1.32.0"), "{out}");
    assert!(out.contains("x86_64-unknown-linux-gnu"), "{out}");
    assert!(out.contains(&dir.display().to_string()), "{out}");

    let o = f.run(&["remove", "onnx-runtime"]);
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(out.contains("removed"), "{out}");
    assert!(!dir.exists());
    let out = text(&f.run(&["caps"]));
    assert!(out.contains("no capabilities installed"), "{out}");
    // Removing it twice says what happened.
    let o = f.run(&["remove", "onnx-runtime"]);
    assert!(!o.status.success() && text(&o).contains("not an installed capability"));
}

#[test]
fn a_sha256_mismatch_refuses_the_download() {
    let f = Fixture::new("checksum");
    std::fs::write(f.artifact(), b"tampered library bytes").unwrap();
    let o = f.run(&["install", "onnx-runtime"]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(out.contains("checksum mismatch"), "{out}");
    assert!(out.contains("the .sha256 says"), "{out}");
    assert!(!f.installed_dir().exists(), "nothing was installed");
}

#[test]
fn a_capability_for_another_target_is_rejected_before_download() {
    let mut f = Fixture::new("target");
    f.target = "wasm32-wasip1".to_string();
    let o = f.run(&["install", "onnx-runtime"]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(
        out.contains("no artifact for target `wasm32-wasip1`")
            && out.contains("x86_64-unknown-linux-gnu"),
        "{out}"
    );
    assert!(!f.cap_path.join("wasm32-wasip1").exists());
}

#[test]
fn an_incompatible_onnx_runtime_version_names_both_versions() {
    let f = Fixture::new("ort-version");
    let changed = std::fs::read_to_string(f.manifest())
        .unwrap()
        .replace("onnx-runtime = \"1.32\"", "onnx-runtime = \"1.33\"");
    std::fs::write(f.manifest(), changed).unwrap();
    let o = f.run(&["install", "onnx-runtime"]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(
        out.contains("ONNX Runtime 1.33") && out.contains("ONNX Runtime 1.32"),
        "{out}"
    );
    assert!(!f.installed_dir().exists());
}

#[test]
fn a_missing_artifact_is_reported_with_its_name() {
    let f = Fixture::new("missing");
    std::fs::remove_file(f.artifact()).unwrap();
    let o = f.run(&["install", "onnx-runtime"]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(
        out.contains("cannot read artifact") && out.contains("libonnxruntime.so.1.32.0"),
        "{out}"
    );
}

#[test]
fn a_specific_version_works_and_an_unknown_one_is_rejected() {
    let f = Fixture::new("versions");
    let o = f.run(&["install", "onnx-runtime@1.32.0"]);
    assert!(o.status.success(), "{}", text(&o));
    let o = f.run(&["install", "onnx-runtime@9.9.9"]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(
        out.contains("no version of native capability `onnx-runtime`"),
        "{out}"
    );
    assert!(out.contains("1.32.0"), "{out}");
}

#[test]
fn the_project_workflow_is_unchanged() {
    let f = Fixture::new("tvx");
    let app = f.root.join("app");
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::write(
        app.join("telvax.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    std::fs::write(app.join("src/main.tvx"), "fn main():\n    pass\n").unwrap();
    let o = Command::new(TVPM)
        .current_dir(&app)
        .env("TELVAX_CAP_PATH", &f.cap_path)
        .env_remove("TVPM_REGISTRY")
        .args(["install"])
        .output()
        .unwrap();
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(out.contains("everything is installed"), "{out}");
    assert!(app.join("telvax.lock").is_file());
    // The help lists the new commands next to the old ones.
    let out = text(&f.run(&["--help"]));
    assert!(
        out.contains("tvpm caps") && out.contains("native capability"),
        "{out}"
    );
}
