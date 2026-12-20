#![forbid(unsafe_code)]

mod commands;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match commands::run_cli(&args) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}
