use std::env;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn main() {
    let mut args = env::args().skip(1);
    let Some(iac) = args.next() else {
        eprintln!("Usage: infra <bicep|terraform>");
        std::process::exit(2);
    };

    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let bicep_main = crate_root.join("bicep").join("main.bicep");
    let tf_dir = crate_root.join("terraform");

    match iac.to_lowercase().as_str() {
        "bicep" => {
            if !bicep_main.exists() {
                eprintln!(
                    "Bicep file not found at {}",
                    bicep_main.display()
                );
                std::process::exit(1);
            }

            if !command_available("az", &["--version"]) {
                eprintln!("Azure CLI (az) not found in PATH. Please install and sign in (az login).");
                std::process::exit(1);
            }

            let location = env::var("AZ_DEPLOY_LOCATION").unwrap_or_else(|_| "brazilsouth".to_string());

            println!("Starting Bicep deployment at subscription scope...\n  template: {}\n  location: {}", bicep_main.display(), &location);

            let status = Command::new("az")
                .args([
                    "deployment",
                    "sub",
                    "create",
                    "--location",
                    &location,
                    "--template-file",
                    bicep_main.to_string_lossy().as_ref(),
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .expect("failed to spawn az process");

            if !status.success() {
                eprintln!("Bicep deployment failed with exit code {:?}", status.code());
                std::process::exit(status.code().unwrap_or(1));
            }

            println!("Bicep deployment completed successfully.");
        }
        "terraform" => {
            if !tf_dir.exists() {
                eprintln!("Terraform directory not found at {}", tf_dir.display());
                std::process::exit(1);
            }

            if !command_available("terraform", &["-version"]) {
                eprintln!("Terraform not found in PATH. Please install Terraform.");
                std::process::exit(1);
            }

            let subscription_id = try_get_subscription_id();
            if subscription_id.is_none() {
                eprintln!("Note: No Azure subscription ID detected from env or az; Terraform may prompt or fail.");
            }

            println!("Running Terraform init in {}", tf_dir.display());
            let status_init = Command::new("terraform")
                .arg("init")
                .current_dir(&tf_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .expect("failed to spawn terraform init");
            if !status_init.success() {
                eprintln!("Terraform init failed with exit code {:?}", status_init.code());
                std::process::exit(status_init.code().unwrap_or(1));
            }

            println!("Running Terraform apply -auto-approve in {}", tf_dir.display());
            let mut apply_cmd = Command::new("terraform");
            apply_cmd.args(["apply", "-auto-approve"]);
            if let Some(sub_id) = &subscription_id {
                apply_cmd.args(["-var", &format!("subscription_id={}", sub_id)]);
            }
            let status_apply = apply_cmd
                .current_dir(&tf_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .expect("failed to spawn terraform apply");
            if !status_apply.success() {
                eprintln!("Terraform apply failed with exit code {:?}", status_apply.code());
                std::process::exit(status_apply.code().unwrap_or(1));
            }

            println!("Terraform apply completed successfully.");
        }
        other => {
            eprintln!("Unknown IaC type: '{}'. Expected 'bicep' or 'terraform'.", other);
            std::process::exit(2);
        }
    }
}

fn command_available(bin: &str, args: &[&str]) -> bool {
    Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn try_get_subscription_id() -> Option<String> {
    if let Ok(v) = env::var("ARM_SUBSCRIPTION_ID") {
        if !v.trim().is_empty() { return Some(v); }
    }
    if let Ok(v) = env::var("AZURE_SUBSCRIPTION_ID") {
        if !v.trim().is_empty() { return Some(v); }
    }

    // Fallback: query via az if available
    if command_available("az", &["--version"]) {
        if let Ok(output) = Command::new("az")
            .args(["account", "show", "--query", "id", "-o", "tsv"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output() {
                if output.status.success() {
                    let mut id = String::from_utf8_lossy(&output.stdout).to_string();
                    id = id.trim().to_string();
                    if !id.is_empty() { return Some(id); }
                }
            }
    }
    None
}
