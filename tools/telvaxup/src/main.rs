//! `telvaxup`: install and switch between Telvax releases.

use std::process::ExitCode;

use telvaxup::{Activate, Config, Outcome};

const USAGE: &str = "\
telvaxup: the Telvax version manager

usage:
  telvaxup install <version> [--use | --no-use] [--force]
                              download and install a release (default: activate if none is active)
  telvaxup use <version>      select an installed version
  telvaxup list               list installed versions (* marks the active one)
  telvaxup active             print the active version
  telvaxup current            print the active version and its bin directory
  telvaxup shims              create/refresh the shims directory (no version required)
  telvaxup uninstall <version> remove an installed version
  telvaxup self update [ver]  update the telvaxup binary itself
  telvaxup self uninstall     remove shims, active selection and PATH lines
  telvaxup --help | --version

Versions live in $TELVAXUP_HOME/versions/<version>/bin (default ~/.telvaxup);
shims live in $TELVAXUP_HOME/shims. Pre-releases such as 1.1.0-rc.2 are supported.

Environment:
  TELVAXUP_HOME             version manager root (default ~/.telvaxup)
  TELVAX_DOWNLOAD_BASE      mirror of https://github.com/telvax/telvax/releases
  TELVAXUP_TARGET           override the detected target triple
  TELVAXUP_LITE=1           install the telvax-lite-<target> asset
  TELVAXUP_NO_MODIFY_PATH=1 do not add the shims directory to your shell startup file
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("--help") | Some("-h") | Some("help") => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some("--version") | Some("-V") => {
            println!("telvaxup {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    let cfg = match Config::from_env() {
        Ok(cfg) => cfg,
        Err(msg) => return fail(msg),
    };
    let result = match args[0].as_str() {
        "install" => cmd_install(&cfg, &args[1..]),
        "use" => single_arg(&args[1..], "use").and_then(|v| telvaxup::use_version(&cfg, v)),
        "list" => telvaxup::list(&cfg),
        "active" => telvaxup::active(&cfg),
        "current" => telvaxup::current(&cfg),
        "shims" => telvaxup::cmd_shims(&cfg),
        "uninstall" => {
            single_arg(&args[1..], "uninstall").and_then(|v| telvaxup::uninstall(&cfg, v))
        }
        "self" => cmd_self(&cfg, &args[1..]),
        other => Err(format!("unknown command `{other}`; run `telvaxup --help`")),
    };
    match result {
        Ok(outcome) => {
            for line in outcome.messages {
                println!("{line}");
            }
            for warning in outcome.warnings {
                eprintln!("warning: {warning}");
            }
            ExitCode::SUCCESS
        }
        Err(msg) => fail(msg),
    }
}

fn fail(msg: String) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::FAILURE
}

fn single_arg<'a>(args: &'a [String], cmd: &str) -> Result<&'a str, String> {
    match args {
        [version] => Ok(version.as_str()),
        _ => Err(format!("usage: telvaxup {cmd} <version>")),
    }
}

fn cmd_install(cfg: &Config, args: &[String]) -> Result<Outcome, String> {
    let mut version = None;
    let mut activate = Activate::Default;
    let mut force = false;
    for arg in args {
        match arg.as_str() {
            "--use" => activate = Activate::Yes,
            "--no-use" => activate = Activate::No,
            "--force" => force = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with('-') => return Err(format!("unknown option `{other}`")),
            other if version.is_none() => version = Some(other),
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    let version =
        version.ok_or("usage: telvaxup install <version> [--use | --no-use] [--force]")?;
    telvaxup::install(cfg, version, activate, force)
}

fn cmd_self(cfg: &Config, args: &[String]) -> Result<Outcome, String> {
    match args {
        [sub] if sub == "update" => telvaxup::self_update(cfg, None),
        [sub, version] if sub == "update" => telvaxup::self_update(cfg, Some(version)),
        [sub] if sub == "uninstall" => telvaxup::self_uninstall(cfg),
        _ => Err("usage: telvaxup self update [version] | self uninstall".into()),
    }
}
