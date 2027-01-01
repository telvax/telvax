//! `telvax doctor`: what this binary can do and how it is set up, for bug reports and for
//! working out why `build` or `--live` does not do what you expect.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The commands `telvax` knows, for the "did you mean" of an unknown one.
pub const COMMANDS: &[&str] = &[
    "check", "lint", "fmt", "migrate", "test", "run", "profile", "repl", "dap", "lsp", "worker",
    "serve", "build", "jit", "infer", "chat", "finetune", "eval", "doctor", "self", "new", "init",
    "add", "publish", "upgrade", "env", "schema", "doc", "version", "help",
];

/// The closest command to `word`, if one is near enough to be a typing slip.
pub fn closest_command(word: &str) -> Option<&'static str> {
    COMMANDS
        .iter()
        .map(|c| (distance(word, c), *c))
        .filter(|(d, _)| *d <= if word.chars().count() >= 4 { 2 } else { 1 })
        .min_by_key(|(d, _)| *d)
        .map(|(_, c)| c)
}

fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut diagonal = row[0];
        row[0] = i;
        for j in 1..=b.len() {
            let above = row[j];
            row[j] = (row[j] + 1)
                .min(row[j - 1] + 1)
                .min(diagonal + usize::from(a[i - 1] != b[j - 1]));
            diagonal = above;
        }
    }
    row[b.len()]
}

fn yes_no(on: bool) -> &'static str {
    if on { "yes" } else { "no" }
}

/// Whether an environment variable is set to something, without showing it (it may be a key).
fn is_set(name: &str) -> &'static str {
    if std::env::var(name).is_ok_and(|v| !v.is_empty()) {
        "set"
    } else {
        "not set"
    }
}

fn find_tool(name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(sibling) = exe.parent().map(|p| p.join(&exe_name))
        && sibling.is_file()
    {
        return Some(sibling);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(&exe_name))
        .find(|c| c.is_file())
}

/// `tvpm --version` (never fails the diagnostic when the program is missing).
fn tool_version(tool: &Path) -> Option<String> {
    let out = Command::new(tool).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.trim().split_whitespace().nth(1)?.to_string())
}

fn in_path(dir: &Path) -> bool {
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|p| {
            p.canonicalize().ok().as_deref() == dir.canonicalize().ok().as_deref() || p == dir
        })
    })
}

/// The first screen: a short check list of the installation, following the shape
/// `[OK] ...` / `[WARN] ...` and ending with `Environment is ready.`
fn diagnostics() -> String {
    let mut out = String::from("Telvax Environment Diagnostics\n\n");
    let mut warn = 0usize;
    let mut line = |status: &str, text: String| {
        if status == "WARN" {
            warn += 1;
        }
        out.push_str(&format!("[{status}] {text}\n"));
    };

    line("OK", format!("Telvax CLI {}", env!("CARGO_PKG_VERSION")));

    match find_tool("tvpm").and_then(|p| tool_version(&p)) {
        Some(v) => line("OK", format!("Package Manager {v}")),
        None => line("WARN", "Package Manager not found (tvpm)".into()),
    }

    let arch = match std::env::consts::ARCH {
        "aarch64" => "ARM64".to_string(),
        "x86_64" => "X86_64".to_string(),
        other => other.to_uppercase(),
    };
    line("OK", format!("Architecture: {arch}"));

    let mut features = vec!["interpreter"];
    if cfg!(feature = "tables") {
        features.push("tables");
    }
    if cfg!(feature = "live") {
        features.push("live");
    }
    if cfg!(feature = "gpu") {
        features.push("gpu");
    }
    line("OK", format!("Runtime ({})", features.join(", ")));

    let builtins = telvax_hir::stdlib::function_paths().count();
    line("OK", format!("Standard Library ({builtins} builtins)"));

    let registry = std::env::var("TVPM_REGISTRY")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| telvax_pkg::registry::DEFAULT_REGISTRY.to_string());
    line("OK", format!("Package Registry ({registry})"));

    if cfg!(feature = "llvm") {
        line("OK", "LLVM backend available".into());
    } else {
        line("WARN", "LLVM backend unavailable".into());
    }

    match find_tool("telvaxup").and_then(|p| tool_version(&p)) {
        Some(v) => line("OK", format!("Version Manager {v}")),
        None => line("WARN", "Version Manager not installed (telvaxup)".into()),
    }

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.canonicalize().ok())
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    match exe_dir {
        Some(dir) if in_path(&dir) => line("OK", "PATH configuration".into()),
        Some(dir) => line(
            "WARN",
            format!("PATH configuration ({} is not on PATH)", dir.display()),
        ),
        None => line(
            "WARN",
            "PATH configuration (cannot locate this executable)".into(),
        ),
    }

    out.push_str("\nEnvironment is ready.\n");
    if warn > 0 {
        out.push_str(&format!(
            "{warn} optional component(s) unavailable; the core toolchain works.\n"
        ));
    }
    out
}

pub fn report() -> String {
    let mut out = diagnostics();
    out.push('\n');
    let editions = telvax_pkg::manifest::EDITIONS.join(", ");
    let value = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let mut line = |text: String| {
        out.push_str(&text);
        out.push('\n');
    };
    line("Details".into());
    line(format!(
        "syntax editions read: {editions} (new packages use {})",
        telvax_pkg::manifest::CURRENT_EDITION
    ));
    line(String::new());
    line("built with:".into());
    line(format!(
        "  tables (CSV, Parquet, SQL)  {}",
        yes_no(cfg!(feature = "tables"))
    ));
    line(format!(
        "  live services (--live)      {}",
        yes_no(cfg!(feature = "live"))
    ));
    line(format!(
        "  GPU (--device gpu)          {}",
        yes_no(cfg!(feature = "gpu"))
    ));
    line(format!(
        "  native backend (build, jit) {}",
        yes_no(cfg!(feature = "llvm"))
    ));
    if !cfg!(feature = "llvm") {
        line("    rebuild with `--features llvm` to use it (see scripts/llvm-env.sh)".into());
    }
    line(format!(
        "  HF safetensors / tokenizer  {}",
        yes_no(cfg!(any(feature = "onnx", feature = "onnx-dynamic")))
    ));
    #[cfg(feature = "cuda")]
    for l in telvax_runtime::cuda::doctor_lines() {
        line(format!("  {l}"));
    }
    #[cfg(not(feature = "cuda"))]
    line("  CUDA (--device cuda)        no (rebuild with `--features cuda`)".into());
    line(String::new());
    line("environment:".into());
    line(format!(
        "  TELVAX_LIVE           {}",
        value("TELVAX_LIVE", "not set")
    ));
    line(format!(
        "  OLLAMA_HOST           {}",
        value("OLLAMA_HOST", "http://localhost:11434 (default)")
    ));
    line(format!(
        "  OPENAI_API_KEY        {}",
        is_set("OPENAI_API_KEY")
    ));
    line(format!(
        "  TELVAX_WORKERS        {}",
        value("TELVAX_WORKERS", "not set")
    ));
    line(format!(
        "  TELVAX_CLUSTER_TOKEN  {}",
        is_set("TELVAX_CLUSTER_TOKEN")
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typo_finds_the_command() {
        assert_eq!(closest_command("chek"), Some("check"));
        assert_eq!(closest_command("biuld"), Some("build"));
        assert_eq!(closest_command("docter"), Some("doctor"));
        assert_eq!(closest_command("upgrede"), Some("upgrade"));
        assert_eq!(closest_command("frobnicate"), None);
        assert_eq!(closest_command("x"), None);
    }

    #[test]
    fn diagnostics_have_the_expected_lines() {
        let text = diagnostics();
        assert!(text.starts_with("Telvax Environment Diagnostics\n"));
        assert!(text.contains(&format!("[OK] Telvax CLI {}", env!("CARGO_PKG_VERSION"))));
        assert!(text.contains("[OK] Architecture: "));
        assert!(text.contains("[OK] Runtime ("));
        assert!(text.contains("[OK] Standard Library ("));
        assert!(text.contains("[OK] Package Registry ("));
        assert!(
            text.contains("[OK] PATH configuration") || text.contains("[WARN] PATH configuration")
        );
        assert!(text.contains("\nEnvironment is ready.\n"));
    }
}
