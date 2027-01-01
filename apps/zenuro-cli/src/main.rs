use clap::{Parser, Subcommand};
use std::path::PathBuf;
use zenuro_cli::{run_eval, run_export_onnx, run_predict, run_register, run_serve, run_train};

#[derive(Parser)]
#[command(name = "zenuro", version, about = "Zenuro Rust-first ML CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Train {
        #[arg(long)]
        config: PathBuf,
    },
    Eval {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
    },
    Predict {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        input: PathBuf,
    },
    Register {
        #[arg(long)]
        registry: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        promote: Option<String>,
    },
    Export {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    Serve {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        #[arg(long)]
        api_key: Option<String>,
    },
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Train { config } => run_train(&config).map(|r| {
            println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
        }),
        Commands::Eval { config, checkpoint } => run_eval(&config, &checkpoint).map(|r| {
            println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
        }),
        Commands::Predict { checkpoint, input } => run_predict(&checkpoint, &input).map(|r| {
            println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
        }),
        Commands::Register {
            registry,
            name,
            checkpoint,
            promote,
        } => run_register(&registry, &name, &checkpoint, promote.as_deref()).map(|v| {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        }),
        Commands::Export { checkpoint, output } => {
            run_export_onnx(&checkpoint, &output).map(|bytes| {
                println!("exported {} bytes to {}", bytes, output.display());
            })
        }
        Commands::Serve {
            checkpoint,
            addr,
            api_key,
        } => run_serve(&checkpoint, &addr, api_key),
    };
    if let Err(err) = res {
        eprintln!("zenuro error: {err}");
        std::process::exit(1);
    }
}
