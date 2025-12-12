//! Quick test to capture screen and save to file

use xcap::Monitor;

fn main() {
    println!("Listing monitors...");
    let monitors = Monitor::all().expect("Failed to get monitors");

    for (i, mon) in monitors.iter().enumerate() {
        println!("  [{}] {} - {}x{}", i, mon.name(), mon.width(), mon.height());
    }

    if let Some(monitor) = monitors.first() {
        println!("\nCapturing from: {}", monitor.name());

        match monitor.capture_image() {
            Ok(img) => {
                let path = "test_capture.png";
                img.save(path).expect("Failed to save");
                println!("Saved to: {}", path);
                println!("Size: {}x{}", img.width(), img.height());
            }
            Err(e) => {
                eprintln!("Capture failed: {:?}", e);
            }
        }
    }
}
