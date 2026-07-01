
mod bindings {
    wit_bindgen::generate!({
        path: "../wit",
        generate_all,
        async: [
            "import:wasmcloud:wasip3-cc-demo-stream/producer@0.1.0#produce",
            "export:wasi:http/handler@0.3.0#handle",
        ],
    });
}

use bindings::exports::wasi::http::handler::Guest as Handler;
use bindings::wasi::http::types::{ErrorCode, Fields, Request, Response};
use bindings::wasmcloud::wasip3_cc_demo_stream::producer;

struct Component;

impl Handler for Component {
    async fn handle(_request: Request) -> Result<Response, ErrorCode> {
        // Pull a byte stream from the linked producer component. This
        // `stream<u8>` handle is created in the producer and travels across
        // the dynamic linker into this component.
        let mut upstream = producer::produce(26).await;

        let headers = Fields::new();
        let (mut tx, rx) = bindings::wit_stream::new::<u8>();
        let (trailers_tx, trailers_rx) = bindings::wit_future::new(|| todo!());

        // Forward producer bytes straight into the HTTP response body, then
        // close. The runtime streams P3 bodies through to hyper, so these
        // reach the client without being buffered in full first.
        wit_bindgen::spawn_local(async move {
            while let Some(byte) = upstream.next().await {
                tx.write_all(vec![byte]).await;
            }
            drop(tx);
            let _ = trailers_tx.write(Ok(None)).await;
        });

        let (response, _result) = Response::new(headers, Some(rx), trailers_rx);
        Ok(response)
    }
}

bindings::export!(Component with_types_in bindings);
