//! PC CLI tester for `hawk_lock_core`.
//!
//! Usage:
//!   cargo run --manifest-path rust_core/Cargo.toml --bin test_cli -- \
//!     --image path/to/photo.jpg --query "red mug" [--model models/yolo_world.onnx] [--threshold 0.45]

use std::env;
use std::process;

use hawk_lock_core::engine::{current_mode, EngineMode};
use hawk_lock_core::{detect_frame, init_model};

struct CliArgs {
    image_path: String,
    query: String,
    model_path: String,
    threshold: f32,
}

fn print_usage() {
    eprintln!(
        "Usage: test_cli --image <path> --query <text> [--model <onnx_path>] [--threshold <0.0..1.0>]"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut image_path = None;
    let mut query = None;
    let mut model_path = "models/yolov8n.onnx".to_string();
    let mut threshold = 0.45_f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--image" | "-i" => {
                i += 1;
                image_path = args.get(i).cloned();
            }
            "--query" | "-q" => {
                i += 1;
                query = args.get(i).cloned();
            }
            "--model" | "-m" => {
                i += 1;
                if let Some(val) = args.get(i) {
                    model_path = val.clone();
                } else {
                    return Err("missing value for --model".to_string());
                }
            }
            "--threshold" | "-t" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing value for --threshold".to_string())?;
                threshold = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid float for --threshold: '{raw}'"))?;
            }
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            unknown => {
                return Err(format!("unknown argument: '{unknown}'"));
            }
        }
        i += 1;
    }

    let image_path = image_path.ok_or_else(|| "missing required --image <path>".to_string())?;
    let query = query.ok_or_else(|| "missing required --query <text>".to_string())?;

    Ok(CliArgs {
        image_path,
        query,
        model_path,
        threshold,
    })
}

fn main() {
    let cli = match parse_args() {
        Ok(args) => args,
        Err(err) => {
            eprintln!("Error: {err}");
            print_usage();
            process::exit(2);
        }
    };

    let img = match image::open(&cli.image_path) {
        Ok(img) => img.to_rgb8(),
        Err(err) => {
            eprintln!("Error: failed to open image '{}': {}", cli.image_path, err);
            process::exit(1);
        }
    };

    let (width, height) = img.dimensions();
    let frame_bytes = img.into_raw();

    let model_loaded = init_model(cli.model_path.clone());
    let mode_str = match current_mode() {
        EngineMode::OnnxWithClip => "ONNX+CLIP",
        EngineMode::Onnx => "ONNX",
        EngineMode::Mock => "MOCK",
    };

    let detections = detect_frame(
        frame_bytes,
        width,
        height,
        cli.query.clone(),
        cli.threshold,
    );

    println!("HawkLock PC CLI");
    println!("  Mode      : {} (model_loaded={})", mode_str, model_loaded);
    println!("  Image     : {} ({}x{})", cli.image_path, width, height);
    println!("  Query     : \"{}\"", cli.query);
    println!("  Threshold : {:.2}", cli.threshold);
    println!("  Results   : {} detection(s)", detections.len());

    for (idx, d) in detections.iter().enumerate() {
        println!(
            "  [{}] label=\"{}\" score={:.3} box=({:.4}, {:.4}, {:.4}, {:.4})",
            idx, d.label, d.score, d.x1, d.y1, d.x2, d.y2
        );
    }
}
