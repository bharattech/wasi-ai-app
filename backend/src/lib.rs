
mod bindings {
    wit_bindgen::generate!({
        generate_all,
        async: [
            "export:wasmcloud:wasip3-cc-demo-stream/producer@0.1.0#produce",
        ],
    });
}

use bindings::exports::wasmcloud::wasip3_cc_demo_stream::producer::Guest;
use wit_bindgen::StreamReader;
use wit_bindgen::spawn_local;
use oxiwhisper::{TranscribeOptions, WhisperModel};
use std::path::Path;

struct Component;

impl Guest for Component {
    async fn produce(_n: u32) -> StreamReader<u8> {
        let (mut tx, rx) = bindings::wit_stream::new::<u8>();

        spawn_local(async move {
            
            let model = WhisperModel::from_file(Path::new("data/ggml-tiny.bin")).unwrap();
            let audio = oxiwhisper::audio::load_wav(Path::new("data/output.wav")).unwrap();
            //let text = model.transcribe(&audio, &TranscribeOptions::default()).unwrap();

            let opts = TranscribeOptions {
                timestamps: true,
                ..TranscribeOptions::default()
            };

            let mut stream = model.stream(opts);
            stream.push_audio(&audio);

            // 4. Retrieve segments (each contains timestamps)
            while let Some(result) = stream.next_segment() {
                match result {
                    Ok(segment) => {
                        let seg = format!(
                            "[{:.2}s -> {:.2}s]: {}",
                            segment.start, // Start time in seconds
                            segment.end,   // End time in seconds
                            segment.text
                        );

                        println!("{}", seg);

                        tx.write_all(seg.into_bytes()).await;

                        // if segment.end > 100.0 {
                        //     break;
                        // }
                    }
                    Err(e) => eprintln!("Error: {e}"),
                }
            }
            
            drop(tx);
        });
        rx
    }
}

bindings::export!(Component with_types_in bindings);
