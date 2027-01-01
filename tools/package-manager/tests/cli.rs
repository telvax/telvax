use std::path::PathBuf;
use std::process::{Command, Output};

const TVPM: &str = env!("CARGO_BIN_EXE_tvpm");

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tvpm-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tvpm(cwd: &std::path::Path, home: &std::path::Path, args: &[&str]) -> Output {
    Command::new(TVPM)
        .current_dir(cwd)
        .env("TVPM_HOME", home)
        .env_remove("TVPM_REGISTRY")
        .args(args)
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

// #586: the version flags print one version line, without the usage banner, and help is unchanged.
#[test]
fn version_flags_print_a_single_version_line() {
    let root = scratch("version");
    let home = root.join("home");
    for flag in ["--version", "-V"] {
        let o = tvpm(&root, &home, &[flag]);
        assert!(o.status.success(), "{}", text(&o));
        let out = String::from_utf8_lossy(&o.stdout);
        assert_eq!(
            out.lines().collect::<Vec<_>>(),
            vec![format!("tvpm {}", env!("CARGO_PKG_VERSION"))],
            "{out}"
        );
        assert!(o.stderr.is_empty(), "{}", text(&o));
    }
    let o = tvpm(&root, &home, &["--help"]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("usage:"));
}

#[test]
fn the_command_line_covers_the_whole_workflow() {
    let root = scratch("workflow");
    let home = root.join("home");
    let reg = root.join("registry");
    let reg_s = reg.to_str().unwrap();

    // A library, published twice.
    let o = tvpm(&root, &home, &["new", "mathx", "--lib"]);
    assert!(o.status.success(), "{}", text(&o));
    let lib = root.join("mathx");
    assert!(lib.join("telvax.toml").is_file() && lib.join("src/lib.tvx").is_file());
    std::fs::write(
        lib.join("src/lib.tvx"),
        r#"
fn double(x: i32) -> i32:
    x * 2
"#,
    )
    .unwrap();
    let o = tvpm(&lib, &home, &["publish", "--registry", reg_s]);
    assert!(
        o.status.success() && text(&o).contains("published mathx 0.1.0"),
        "{}",
        text(&o)
    );
    assert!(
        !tvpm(&lib, &home, &["publish", "--registry", reg_s])
            .status
            .success(),
        "republishing the same version fails"
    );

    // An application that uses it.
    assert!(tvpm(&root, &home, &["new", "app"]).status.success());
    let app = root.join("app");
    assert!(
        tvpm(&root, &home, &["new", "app"]).status.code() == Some(1),
        "an existing project is not overwritten"
    );
    let o = tvpm(&app, &home, &["add", "mathx", "--registry", reg_s]);
    assert!(o.status.success(), "{}", text(&o));
    let manifest = std::fs::read_to_string(app.join("telvax.toml")).unwrap();
    assert!(manifest.contains("mathx = \"^0.1.0\""), "{manifest}");

    let o = tvpm(&app, &home, &["install", "--registry", reg_s]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(
        text(&o).contains("mathx 0.1.0") && text(&o).contains("downloaded"),
        "{}",
        text(&o)
    );
    assert!(app.join("telvax.lock").is_file());
    let tree = text(&tvpm(&app, &home, &["tree"]));
    assert!(
        tree.contains("app 0.1.0") && tree.contains("└── mathx 0.1.0"),
        "{tree}"
    );

    let found = text(&tvpm(&app, &home, &["search", "math", "--registry", reg_s]));
    assert!(found.contains("mathx 0.1.0"), "{found}");

    let o = tvpm(&app, &home, &["remove", "mathx"]);
    assert!(o.status.success());
    assert!(
        !std::fs::read_to_string(app.join("telvax.toml"))
            .unwrap()
            .contains("mathx")
    );
    assert!(!tvpm(&app, &home, &["remove", "mathx"]).status.success());
}

#[test]
fn path_dependencies_and_bad_input() {
    let root = scratch("paths");
    let home = root.join("home");
    assert!(
        tvpm(&root, &home, &["new", "shared", "--lib"])
            .status
            .success()
    );
    assert!(tvpm(&root, &home, &["new", "app"]).status.success());
    let app = root.join("app");
    let o = tvpm(&app, &home, &["add", "shared", "--path", "../shared"]);
    assert!(o.status.success(), "{}", text(&o));
    let o = tvpm(&app, &home, &["lock"]);
    assert!(
        o.status.success() && text(&o).contains("shared 0.1.0"),
        "{}",
        text(&o)
    );

    let o = tvpm(&app, &home, &["add", "wrong", "--path", "../shared"]);
    assert!(
        !o.status.success() && text(&o).contains("not `wrong`"),
        "{}",
        text(&o)
    );
    let o = tvpm(&root, &home, &["new", "Bad-Name"]);
    assert!(!o.status.success() && text(&o).contains("invalid package name"));
    let o = tvpm(&root, &home, &["lock"]);
    assert!(
        !o.status.success() && text(&o).contains("no telvax.toml"),
        "{}",
        text(&o)
    );
    assert!(text(&tvpm(&root, &home, &["--help"])).contains("the Telvax package manager"));
    assert_eq!(tvpm(&root, &home, &["frobnicate"]).status.code(), Some(2));
}

#[test]
fn yank_hides_a_version_from_new_installs() {
    let root = scratch("yank");
    let home = root.join("home");
    let reg = root.join("registry");
    let reg_s = reg.to_str().unwrap();
    assert!(
        tvpm(&root, &home, &["new", "lib1", "--lib"])
            .status
            .success()
    );
    let lib = root.join("lib1");
    assert!(
        tvpm(&lib, &home, &["publish", "--registry", reg_s])
            .status
            .success()
    );
    let o = tvpm(&lib, &home, &["yank", "lib1", "0.1.0", "--registry", reg_s]);
    assert!(
        o.status.success() && text(&o).contains("yanked lib1 0.1.0"),
        "{}",
        text(&o)
    );
    assert!(tvpm(&root, &home, &["new", "app2"]).status.success());
    let app = root.join("app2");
    let o = tvpm(&app, &home, &["add", "lib1@0.1", "--registry", reg_s]);
    assert!(o.status.success());
    let o = tvpm(&app, &home, &["lock", "--registry", reg_s]);
    assert!(
        !o.status.success() && text(&o).contains("no version of `lib1`"),
        "{}",
        text(&o)
    );
    assert!(
        tvpm(
            &lib,
            &home,
            &["yank", "lib1", "0.1.0", "--undo", "--registry", reg_s]
        )
        .status
        .success()
    );
    assert!(
        tvpm(&app, &home, &["lock", "--registry", reg_s])
            .status
            .success()
    );
}

#[test]
fn the_templates_pass_check_and_publish_refuses_a_broken_package() {
    let root = scratch("templates");
    let home = root.join("home");
    let reg = root.join("registry");
    let reg_s = reg.to_str().unwrap();
    // The files `new` writes are valid Telvax, for a binary and for a library.
    for (name, lib) in [("fresh", false), ("freshlib", true)] {
        let args: Vec<&str> = if lib {
            vec!["new", name, "--lib"]
        } else {
            vec!["new", name]
        };
        let o = tvpm(&root, &home, &args);
        assert!(o.status.success(), "{}", text(&o));
        let src = std::fs::read_to_string(root.join(name).join("src").join(if lib {
            "lib.tvx"
        } else {
            "main.tvx"
        }))
        .unwrap();
        let (_, errors) = telvax_parser::parse(&src);
        assert!(errors.is_empty(), "{name}: {errors:?}");
    }
    // A fresh library publishes, since it checks.
    let o = tvpm(
        &root.join("freshlib"),
        &home,
        &["publish", "--registry", reg_s],
    );
    assert!(o.status.success(), "{}", text(&o));
    // A broken one does not, and the diagnostics are shown.
    let broken = root.join("broken");
    assert!(
        tvpm(&root, &home, &["new", "broken", "--lib"])
            .status
            .success()
    );
    std::fs::write(
        broken.join("src/lib.tvx"),
        "fn bad() -> Int:\n    \"not an int\"\n",
    )
    .unwrap();
    let o = tvpm(&broken, &home, &["publish", "--registry", reg_s]);
    let out = text(&o);
    assert!(!o.status.success(), "{out}");
    assert!(
        out.contains("mismatched types") && out.contains("was not published"),
        "{out}"
    );
    assert!(
        !text(&tvpm(
            &root,
            &home,
            &["search", "broken", "--registry", reg_s]
        ))
        .contains("broken 0.1.0")
    );
}

#[test]
fn update_reports_what_moved() {
    let root = scratch("update");
    let home = root.join("home");
    let reg = root.join("registry");
    let reg_s = reg.to_str().unwrap();
    let publish_lib = |version: &str| {
        let lib = root.join("mathx");
        if !lib.exists() {
            assert!(
                tvpm(&root, &home, &["new", "mathx", "--lib"])
                    .status
                    .success()
            );
        }
        let manifest = std::fs::read_to_string(lib.join("telvax.toml")).unwrap();
        let old = manifest.lines().find(|l| l.starts_with("version")).unwrap();
        std::fs::write(
            lib.join("telvax.toml"),
            manifest.replace(old, &format!("version = \"{version}\"")),
        )
        .unwrap();
        let o = tvpm(&lib, &home, &["publish", "--registry", reg_s]);
        assert!(o.status.success(), "{}", text(&o));
    };
    publish_lib("1.0.0");
    assert!(tvpm(&root, &home, &["new", "app"]).status.success());
    let app = root.join("app");
    assert!(
        tvpm(&app, &home, &["add", "mathx@^1", "--registry", reg_s])
            .status
            .success()
    );
    let o = tvpm(&app, &home, &["update", "--registry", reg_s]);
    assert!(text(&o).contains("added mathx 1.0.0"), "{}", text(&o));
    let o = tvpm(&app, &home, &["update", "--registry", reg_s]);
    assert!(
        text(&o).contains("everything is up to date"),
        "{}",
        text(&o)
    );
    publish_lib("1.2.0");
    let o = tvpm(&app, &home, &["update", "mathx", "--registry", reg_s]);
    let out = text(&o);
    assert!(
        o.status.success()
            && out.contains("updated mathx 1.0.0 -> 1.2.0")
            && out.contains("downloaded mathx 1.2.0"),
        "{out}"
    );
    let o = tvpm(&app, &home, &["update", "nope", "--registry", reg_s]);
    assert!(
        !o.status.success() && text(&o).contains("`nope` is not a registry package"),
        "{}",
        text(&o)
    );
}

#[test]
fn new_with_a_template_writes_the_project_files_and_an_unknown_one_writes_nothing() {
    let root = scratch("template");
    let home = root.join("home");
    let o = tvpm(&root, &home, &["new", "kit", "--template", "lib"]);
    assert!(o.status.success(), "{}", text(&o));
    let kit = root.join("kit");
    for file in [
        "telvax.toml",
        ".gitignore",
        "src/lib.tvx",
        "src/test_lib.tvx",
        "README.md",
        "CHANGELOG.md",
        "Makefile",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
    ] {
        assert!(kit.join(file).is_file(), "{file} is missing");
    }
    // The template's `lib.tvx` replaces the plain one, and the README names the package.
    let lib = std::fs::read_to_string(kit.join("src/lib.tvx")).unwrap();
    assert!(
        lib.contains("fn greet") && !lib.contains("hello from a library"),
        "{lib}"
    );
    assert!(
        std::fs::read_to_string(kit.join("README.md"))
            .unwrap()
            .contains("tvpm add kit")
    );
    // Without `--template` nothing else is written, as before.
    assert!(
        tvpm(&root, &home, &["new", "plain", "--lib"])
            .status
            .success()
    );
    assert!(!root.join("plain/Makefile").exists() && !root.join("plain/README.md").exists());
    // A template that does not exist is an error before anything is created.
    let o = tvpm(&root, &home, &["new", "nope", "--template", "worker"]);
    assert!(!o.status.success());
    assert!(
        text(&o).contains("unknown template `worker`") && text(&o).contains("lib, job, service"),
        "{}",
        text(&o)
    );
    assert!(!root.join("nope").exists());
}

#[test]
fn the_job_and_service_templates_make_a_package_with_a_main_and_a_dockerfile() {
    let root = scratch("apps");
    let home = root.join("home");
    for (template, entry_has) in [("job", "fn main(who: Text"), ("service", "@endpoint(GET")] {
        let name = format!("my_{template}");
        let o = tvpm(&root, &home, &["new", &name, "--template", template]);
        assert!(o.status.success(), "{}", text(&o));
        let dir = root.join(&name);
        for file in [
            "src/main.tvx",
            "src/test_main.tvx",
            "Dockerfile",
            ".dockerignore",
            "Makefile",
            ".github/workflows/ci.yml",
        ] {
            assert!(dir.join(file).is_file(), "{template}: {file} is missing");
        }
        // A program, not a library: no `lib.tvx`, and the template's `main.tvx` replaced the plain one.
        assert!(
            !dir.join("src/lib.tvx").exists(),
            "{template} wrote a lib.tvx"
        );
        let main = std::fs::read_to_string(dir.join("src/main.tvx")).unwrap();
        assert!(
            main.contains(entry_has) && !main.contains("hello, world\")\n    0"),
            "{template}: {main}"
        );
        assert!(
            std::fs::read_to_string(dir.join("README.md"))
                .unwrap()
                .contains(&name)
        );
    }
}

#[test]
fn registry_check_passes_a_valid_change_and_lists_the_problems_of_a_bad_one() {
    let root = scratch("registry-check");
    let home = root.join("home");
    let base = root.join("base");
    std::fs::create_dir_all(base.join("index")).unwrap();
    std::fs::write(base.join("names.json"), "[]\n").unwrap();
    let head = root.join("head");
    let lib = root.join("mathy");
    std::fs::create_dir_all(lib.join("src")).unwrap();
    std::fs::write(
        lib.join("telvax.toml"),
        "[package]\nname = \"mathy\"\nversion = \"0.1.0\"\nlicense = \"MIT\"\ndescription = \"Math\"\n",
    )
    .unwrap();
    std::fs::write(lib.join("src/lib.tvx"), "fn one() -> Int:\n    1\n").unwrap();
    let (head_s, base_s) = (head.to_str().unwrap(), base.to_str().unwrap());
    assert!(
        tvpm(&lib, &home, &["publish", "--registry", head_s])
            .status
            .success()
    );
    std::fs::write(head.join("owners.json"), "{\"mathy\": [\"ana\"]}\n").unwrap();
    let o = tvpm(
        &root,
        &home,
        &[
            "registry", "check", head_s, "--base", base_s, "--author", "ana",
        ],
    );
    assert!(
        o.status.success() && text(&o).contains("the registry is valid (1 new version(s))"),
        "{}",
        text(&o)
    );
    let o = tvpm(
        &root,
        &home,
        &[
            "registry", "check", head_s, "--base", base_s, "--author", "bob",
        ],
    );
    assert!(!o.status.success(), "{}", text(&o));
    assert!(
        text(&o).contains("problem: `mathy`: bob is not an owner of it in owners.json"),
        "{}",
        text(&o)
    );
    // A registry given as a URL cannot be written to: the message says how to publish.
    let o = tvpm(&lib, &home, &["publish"]);
    assert!(
        text(&o).contains("clone https://github.com/telvax/registry"),
        "{}",
        text(&o)
    );
}

/// `tvpm` passes `build --serve`/`--bundle` and a file of the package to `telvax`; a fake `telvax` prints what it gets.
#[cfg(unix)]
#[test]
fn the_commands_reach_telvax_with_the_file_and_the_build_mode() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("passthrough");
    let home = root.join("home");
    let app = root.join("app");
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::write(
        app.join("telvax.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    std::fs::write(app.join("src/main.tvx"), "fn main():\n    pass\n").unwrap();
    std::fs::write(app.join("src/api.tvx"), "fn main():\n    pass\n").unwrap();
    let fake = root.join("fake-telvax");
    std::fs::write(&fake, "#!/bin/sh\necho \"$@\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let call = |args: &[&str]| -> String {
        let o = Command::new(TVPM)
            .current_dir(&app)
            .env("TVPM_HOME", &home)
            .env("TELVAX_BIN", &fake)
            .env_remove("TVPM_REGISTRY")
            .args(args)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", text(&o));
        // `tvpm` prints the real path of the package: on macOS the temporary folder is behind a link (`/private`).
        let real = app.canonicalize().unwrap();
        String::from_utf8_lossy(&o.stdout)
            .trim()
            .replace(real.to_str().unwrap(), "APP")
            .replace(app.to_str().unwrap(), "APP")
    };
    assert_eq!(
        call(&["build", "--bundle", "-o", "job"]),
        "build --bundle APP/src/main.tvx -o job"
    );
    assert_eq!(
        call(&["build", "--serve"]),
        "build --serve APP/src/main.tvx"
    );
    assert_eq!(
        call(&["serve", "src/api.tvx", "--port", "9000"]),
        "serve src/api.tvx --port 9000"
    );
    assert_eq!(
        call(&["build", "--serve", "src/api.tvx", "-o", "api"]),
        "build --serve src/api.tvx -o api"
    );
    assert_eq!(call(&["run"]), "run APP/src/main.tvx main");
    assert_eq!(
        call(&["run", "src/api.tvx", "other"]),
        "run src/api.tvx other"
    );
}
