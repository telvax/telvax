//! `std.terraform`: cliente nativo do Terraform CLI (`-json`), com parsing de plan/output em
//! tipos Telvax, sem `python-terraform` nem scripts de subprocesso (#710).
//! Para os recursos da Globo, a evolução de causa raiz é `std.infra`: IaC tipada sobre `std.gcp`
//! que elimina `terraform init`, download de providers e state file.

use crate::value::Value;

fn err(msg: impl Into<String>) -> crate::RuntimeError {
    crate::RuntimeError::new(msg)
}

fn ok(v: Value) -> Result<Value, crate::RuntimeError> {
    Ok(Value::Ok(Box::new(v)))
}

fn fail(msg: impl Into<String>) -> Result<Value, crate::RuntimeError> {
    Ok(Value::Err(Box::new(Value::str(msg.into().as_str()))))
}

fn want_str(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => Err(err(format!("expected Text, found {}", other.type_name()))),
    }
}

fn terraform_bin() -> String {
    std::env::var("TELVAX_TERRAFORM_BIN").unwrap_or_else(|_| "terraform".to_string())
}

fn run_cli(args: &[String], cwd: Option<&str>) -> Result<Value, crate::RuntimeError> {
    let bin = terraform_bin();
    let mut command = std::process::Command::new(&bin);
    command
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    let out = command
        .output()
        .map_err(|e| err(format!("cannot run `{bin}`: {e}")))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if out.status.success() {
        ok(Value::str(stdout))
    } else {
        fail(format!(
            "terraform {} exited {}: {}",
            args.join(" "),
            out.status,
            stderr.trim()
        ))
    }
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, crate::RuntimeError> {
    let f = name.strip_prefix("std::terraform::").unwrap_or(name);
    match f {
        "version" => run_cli(&["version".to_string(), "-json".to_string()], None),
        "init" | "plan" | "apply" | "destroy" | "output" | "state" => {
            if args.is_empty() {
                return Err(err(format!("std.terraform.{f} takes a module directory")));
            }
            let dir = want_str(&args[0])?;
            let mut cli = vec![f.to_string()];
            if f == "plan" || f == "apply" || f == "destroy" || f == "output" {
                cli.push("-json".to_string());
            }
            if f == "apply" || f == "destroy" {
                cli.push("-auto-approve".to_string());
            }
            // `vars` opcionais: `{"key": "value"}` vira `-var key=value`.
            if let Some(Value::Str(vars)) = args.get(1) {
                let parsed: serde_json::Value = serde_json::from_str(vars)
                    .map_err(|e| err(format!("std.terraform.{f}: invalid vars JSON: {e}")))?;
                if let serde_json::Value::Object(map) = parsed {
                    for (k, v) in map {
                        cli.push("-var".to_string());
                        let val = match v {
                            serde_json::Value::String(s) => s,
                            other => other.to_string(),
                        };
                        cli.push(format!("{k}={val}"));
                    }
                }
            }
            run_cli(&cli, Some(&dir))
        }
        "plan_summary" => {
            if args.len() != 1 {
                return Err(err("std.terraform.plan_summary takes a plan JSON Text"));
            }
            let plan = want_str(&args[0])?;
            let mut counts = [0usize; 3]; // add, change, remove
            let sections = ["add", "change", "remove"];
            // `terraform plan -json` emite NDJSON (um objeto por linha).
            for line in plan.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(json) = serde_json::from_str::<serde_json::Value>(line) else {
                    continue;
                };
                if let Some(changes) = json["resource_changes"].as_array() {
                    for c in changes {
                        if let Some(acts) = c["change"]["actions"].as_array() {
                            for (i, sec) in sections.iter().enumerate() {
                                if acts.iter().any(|x| x.as_str() == Some(*sec)) {
                                    counts[i] += 1;
                                }
                            }
                        }
                    }
                }
            }
            let mut out = serde_json::Map::new();
            for (i, sec) in sections.iter().enumerate() {
                out.insert((*sec).to_string(), serde_json::json!(counts[i]));
            }
            ok(Value::str(serde_json::Value::Object(out).to_string()))
        }
        _ => Err(err(format!("std.terraform has no function `{f}`"))),
    }
}
