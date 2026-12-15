// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

// ── The protocol, over a real socket ────────────────────────────────────

/// A running server with an ordinary thread standing in for the GUI.
///
/// This is what [`super::super::serve`] taking a wake *closure* rather than an
/// `EventLoopProxy` buys: the transport can be driven end to end with no event
/// loop, no window and no GPU, so the handshake, the tool list, a real tool
/// call and the `Origin` rejection are all covered by a normal `cargo test`.
struct RunningServer {
    address: std::net::SocketAddr,
    /// Kept for the life of the test. The stand-in GUI loop ends when the
    /// server's sender is dropped, which happens when the task does.
    _gui: std::thread::JoinHandle<()>,
}

fn running_server() -> RunningServer {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<super::super::Request>();
    let address = super::super::serve(0, tx, Default::default(), || {})
        .expect("an ephemeral port is bindable")
        .address;

    // The stand-in for `App::drain_mcp`: one owner of the state, applying one
    // command at a time. Exactly the discipline the real frame keeps, which is
    // the point — the transport must not need anything more than this.
    //
    // The thread builds its state, then says it is ready, and this function
    // returns only after that. A request the test sends is then answered as
    // soon as the transport and `apply` allow, so the server's apply timeout
    // measures the round trip alone and not the fixture's build, which on a
    // loaded machine can take long enough to time out.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
    let gui = std::thread::spawn(move || {
        let (mut state, mut viewer) = two_reconstructions();
        ready_tx
            .send(())
            .expect("running_server waits for the ready signal");
        while let Some(super::super::Request { command, reply }) = rx.blocking_recv() {
            let answer = match apply(&mut state, &mut viewer, command) {
                Outcome::Done(answer) => answer,
                // No frame here to render, so the one deferred tool says so
                // rather than hanging the caller until the timeout.
                Outcome::Deferred(_) => Err(ToolError::new("no frame in this harness")),
                Outcome::Quit(value) => Ok(ToolOutput::Json(value)),
            };
            let _ = reply.send(answer);
        }
    });
    ready_rx
        .recv()
        .expect("the stand-in GUI thread builds its state and says it is ready");

    RunningServer { address, _gui: gui }
}

/// POST one JSON-RPC body to the endpoint and return `(status, body)`.
///
/// Hand-written HTTP/1.1 rather than an HTTP client dev-dependency: a POST with
/// a JSON body and a connection-close response is a dozen lines, and the point
/// of the test is the bytes on the wire.
///
/// The read timeout is ten seconds longer than the server's apply timeout, so
/// a call the stand-in GUI thread is slow to answer fails with the server's
/// own "did not answer" message rather than with an I/O timeout here.
fn post(server: &RunningServer, body: &str, extra_headers: &[(&str, &str)]) -> (u16, String) {
    use std::io::{Read as _, Write as _};

    let mut stream =
        std::net::TcpStream::connect(server.address).expect("the endpoint is listening");
    stream
        .set_read_timeout(Some(
            super::super::server::APPLY_TIMEOUT + std::time::Duration::from_secs(10),
        ))
        .expect("a read timeout is settable");
    let mut request = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\nContent-Length: {}\r\n\
         Connection: close\r\n",
        server.address.port(),
        body.len()
    );
    for (name, value) in extra_headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str("\r\n");
    request.push_str(body);
    stream
        .write_all(request.as_bytes())
        .expect("the request is writable");

    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .expect("the response is readable");
    let response = String::from_utf8_lossy(&response).into_owned();
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status line in {response:?}"));
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_string())
        .unwrap_or_default();
    (status, body)
}

/// The JSON object of a response body, whether it arrived as
/// `application/json`, chunked, or inside an SSE frame.
fn rpc_body(body: &str) -> Value {
    let json = body
        .lines()
        .map(|line| line.strip_prefix("data: ").unwrap_or(line).trim())
        .find(|line| line.starts_with('{'))
        .unwrap_or_else(|| panic!("no JSON in {body:?}"));
    serde_json::from_str(json).unwrap_or_else(|e| panic!("{e} in {json:?}"))
}

/// The JSON-RPC `result`, asserting there was no `error` beside it.
fn rpc_result(body: &str) -> Value {
    let parsed = rpc_body(body);
    assert_eq!(parsed["error"], Value::Null, "JSON-RPC error in {parsed}");
    parsed["result"].clone()
}

const PROTOCOL_VERSION: &str = "2025-06-18";

fn initialize_body() -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"{PROTOCOL_VERSION}","capabilities":{{}},"clientInfo":{{"name":"sfm-explorer-test","version":"0"}}}}}}"#
    )
}

#[test]
fn the_endpoint_completes_a_handshake_and_advertises_its_tools() {
    let server = running_server();

    let (status, body) = post(&server, &initialize_body(), &[]);
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert!(
        result["capabilities"]["tools"].is_object(),
        "the server declares the tools capability: {result}"
    );
    // The viewer introduces itself, not the SDK. `ServerConfig::new` fills
    // `serverInfo` from `rmcp`'s own build environment, so a handler that does
    // not set it announces `{"name":"rmcp","version":"3.7.0"}` — which is what
    // a client lists the server as and what a human reads in a failure report.
    assert_eq!(
        result["serverInfo"]["name"],
        json!("sfm-explorer"),
        "{result}"
    );
    assert_eq!(
        result["serverInfo"]["version"],
        json!(env!("CARGO_PKG_VERSION")),
        "{result}"
    );
    assert_eq!(
        result["serverInfo"]["title"],
        json!("SfM Explorer"),
        "{result}"
    );
    assert!(
        result["instructions"]
            .as_str()
            .expect("instructions")
            .contains("get_scene"),
        "the instructions point an agent at the first call it should make"
    );

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(status, 200, "{body}");
    let listed: Vec<String> = rpc_result(&body)["tools"]
        .as_array()
        .expect("a tool array")
        .iter()
        .map(|tool| tool["name"].as_str().expect("a name").to_string())
        .collect();
    let advertised: Vec<String> = tools::catalog()
        .iter()
        .map(|spec| spec.name.to_string())
        .collect();
    assert_eq!(listed, advertised);
}

#[test]
fn a_tool_call_reaches_the_gui_thread_and_comes_back() {
    let server = running_server();
    post(&server, &initialize_body(), &[]);

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"get_scene","arguments":{}}}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert_ne!(result["isError"], json!(true), "{result}");
    let labels: Vec<&str> = result["structuredContent"]["scene"]
        .as_array()
        .expect("a scene array")
        .iter()
        .map(|node| node["label"].as_str().expect("a label"))
        .collect();
    assert_eq!(labels, ["alpha", "beta"]);
}

/// A viewer refusal is a tool-level error the agent can read and act on, not a
/// transport failure it has to guess at.
#[test]
fn a_viewer_refusal_arrives_as_an_is_error_result() {
    let server = running_server();
    post(&server, &initialize_body(), &[]);

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"select_reconstruction","arguments":{"reconstruction_label":"gamma"}}}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert_eq!(result["isError"], json!(true), "{result}");
    let text = result["content"][0]["text"].as_str().expect("a message");
    assert!(text.contains("gamma") && text.contains("alpha"), "{text}");
}

/// A `quit`'s reply is in the server's hands when the viewer stops its
/// endpoint, and the caller still gets it: the stop closes the port to new
/// calls at once and lets a call in flight write its reply.
#[test]
fn a_call_in_flight_is_answered_before_the_endpoint_stops() {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<super::super::Request>();
    let endpoint = super::super::serve(0, tx, Default::default(), || {})
        .expect("an ephemeral port is bindable");
    let address = endpoint.address;
    let (received_tx, received_rx) = std::sync::mpsc::channel::<()>();
    // The GUI stand-in holds the call until the listener has closed, so the
    // reply can only arrive through a server that is already stopping.
    // Binding the port again is the check that the listener is gone: a
    // refused connect takes Windows about two seconds to report, a bind does
    // not wait.
    //
    // As in `running_server`, the stand-in says it is ready once it has built
    // its state, and the client starts only then, so the timeouts below
    // measure the call and the stop and not the fixture's build.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
    let gui = std::thread::spawn(move || {
        let (mut state, mut viewer) = two_reconstructions();
        ready_tx
            .send(())
            .expect("the test waits for the ready signal");
        let super::super::Request { command, reply } = rx.blocking_recv().expect("the call");
        received_tx.send(()).expect("the test is waiting");
        let asked = std::time::Instant::now();
        while std::net::TcpListener::bind(address).is_err() {
            assert!(
                asked.elapsed() < std::time::Duration::from_secs(20),
                "the port is still held while the endpoint stops"
            );
            std::thread::yield_now();
        }
        let answer = match apply(&mut state, &mut viewer, command) {
            Outcome::Quit(value) => Ok(ToolOutput::Json(value)),
            _ => Err(ToolError::new("quit did not answer with Outcome::Quit")),
        };
        let _ = reply.send(answer);
    });
    ready_rx
        .recv()
        .expect("the stand-in GUI thread builds its state and says it is ready");
    let client = std::thread::spawn(move || {
        let server = RunningServer { address, _gui: gui };
        post(
            &server,
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"quit","arguments":{}}}"#,
            &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
        )
    });

    received_rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the call reached the GUI stand-in");
    assert!(
        endpoint.stop(std::time::Duration::from_secs(20)),
        "the endpoint did not stop"
    );

    let (status, body) = client.join().expect("the client thread");
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert_ne!(result["isError"], json!(true), "{result}");
    assert_eq!(
        result["structuredContent"]["quitting"],
        json!(true),
        "{result}"
    );
}

/// Once the viewer's event loop has ended it closes its end of the channel, and
/// a call that comes in before the endpoint stops is refused as quitting, as a
/// tool-level error rather than a transport failure.
#[test]
fn a_call_after_the_viewer_closed_its_queue_is_refused_as_quitting() {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<super::super::Request>();
    drop(rx);
    let address = super::super::serve(0, tx, Default::default(), || {})
        .expect("an ephemeral port is bindable")
        .address;
    let server = RunningServer {
        address,
        _gui: std::thread::spawn(|| {}),
    };
    post(&server, &initialize_body(), &[]);

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"get_scene","arguments":{}}}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert_eq!(result["isError"], json!(true), "{result}");
    assert_eq!(
        result["content"][0]["text"],
        json!(super::super::write::QUITTING),
        "{result}"
    );
}

/// A page the user has open must not be able to drive their viewer. The
/// allowlist is the endpoint's own loopback origins, so any other `Origin` is
/// rejected before the request reaches a tool.
#[test]
fn a_foreign_origin_is_rejected() {
    let server = running_server();

    let (status, _) = post(
        &server,
        &initialize_body(),
        &[("Origin", "http://evil.example")],
    );
    assert_eq!(status, 403);

    // …while the endpoint's own origin is fine, and so is no origin at all,
    // which is what a real MCP client sends.
    let own = format!("http://127.0.0.1:{}", server.address.port());
    let (status, _) = post(&server, &initialize_body(), &[("Origin", &own)]);
    assert_eq!(status, 200);
    let (status, _) = post(&server, &initialize_body(), &[]);
    assert_eq!(status, 200);
}

/// Arguments that do not fit the advertised schema are the *client's* problem,
/// so they come back as a JSON-RPC error rather than as a tool result.
#[test]
fn a_malformed_argument_is_a_protocol_error() {
    let server = running_server();
    post(&server, &initialize_body(), &[]);

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"list_camera_images","arguments":{"offset":"soon"}}}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(status, 200, "{body}");
    let parsed = rpc_body(&body);
    let message = parsed["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("expected a JSON-RPC error in {parsed}"));
    assert!(message.contains("offset"), "{message}");
}

/// The newest revision a real client asks for. The server may negotiate *down*
/// from this — 2026-07-28 has no `initialize`, so `rmcp` 3.9 answers one that
/// names it with 2025-11-25 — which is the point:
/// the test asks the way a current client asks and then works with whatever
/// comes back, so an SDK bump changes what is exercised without breaking it.
const NEWEST_PROTOCOL_VERSION: &str = "2026-07-28";

/// `tools/list` carries `ttlMs` and `cacheScope` at the revision a real client
/// negotiates.
///
/// SEP-2549 made both mandatory on a list result. `rmcp` models them as
/// `Option` so one type can serve the older revisions too, which means a
/// handler that simply does not set them compiles, passes a 2025-06-18
/// conformance check, and is then **rejected outright** by a current client:
/// the server shows as connected, its tool list fails schema validation, and
/// its tools are absent for the whole session with only a message about
/// `ttlMs` to explain why. That is exactly how this was found — by attaching
/// Claude Code to it — and this test is why it cannot come back.
#[test]
fn the_tool_list_carries_the_cache_hints_a_current_client_requires() {
    let server = running_server();
    let (status, body) = post(
        &server,
        &format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"{NEWEST_PROTOCOL_VERSION}","capabilities":{{}},"clientInfo":{{"name":"t","version":"0"}}}}}}"#
        ),
        &[],
    );
    assert_eq!(status, 200, "{body}");
    let negotiated = rpc_result(&body)["protocolVersion"]
        .as_str()
        .expect("a negotiated version")
        .to_string();

    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        &[("MCP-Protocol-Version", &negotiated)],
    );
    assert_eq!(status, 200, "{body}");
    let result = rpc_result(&body);
    assert!(
        result["ttlMs"].is_number(),
        "ttlMs must be present and numeric at {negotiated}: {result}"
    );
    assert!(
        matches!(result["cacheScope"].as_str(), Some("public" | "private")),
        "cacheScope must be present and public/private at {negotiated}: {result}"
    );
    assert!(!result["tools"].as_array().expect("tools").is_empty());
}

/// The catalog is not advertised as cacheable. It is fixed within one task
/// but changes across a rebuild, and the viewer exists to be rebuilt — a client
/// holding a cached list across a relaunch would call tools the new binary no
/// longer has.
#[test]
fn the_tool_list_is_not_cacheable() {
    let server = running_server();
    post(&server, &initialize_body(), &[]);
    let (_, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        &[("MCP-Protocol-Version", PROTOCOL_VERSION)],
    );
    assert_eq!(rpc_result(&body)["ttlMs"], json!(0));
}

/// `sfm explorer-call` reads the catalog and runs the parse in its own process,
/// through [`crate::tool_catalog`] and [`crate::validate_tool_call`], and
/// compares that catalog with the running viewer's `tools/list`. So what those
/// two give has to be what the endpoint serves: the same entries in the same
/// order, and the same refusal message for arguments that do not parse.
#[test]
fn the_exported_catalog_and_validation_match_what_the_endpoint_serves() {
    let server = running_server();
    let (status, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        &[],
    );
    assert_eq!(status, 200, "{body}");
    let listed = rpc_result(&body)["tools"]
        .as_array()
        .expect("a tool array")
        .clone();
    let exported = crate::tool_catalog();
    assert_eq!(listed.len(), exported.len());
    for (served, local) in listed.iter().zip(&exported) {
        assert_eq!(served["name"], json!(local.name));
        for key in ["name", "description", "inputSchema", "annotations"] {
            assert_eq!(served[key], local.advertised[key], "{} {key}", local.name);
        }
    }

    let arguments = json!({"offset": "soon"});
    let local = crate::validate_tool_call("list_camera_images", arguments.as_object())
        .expect_err("a string offset does not parse");
    let (_, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"list_camera_images","arguments":{"offset":"soon"}}}"#,
        &[],
    );
    assert_eq!(rpc_body(&body)["error"]["message"], json!(local));

    let local = crate::validate_tool_call("get_scen", None).expect_err("no such tool");
    let (_, body) = post(
        &server,
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"get_scen","arguments":{}}}"#,
        &[],
    );
    assert_eq!(rpc_body(&body)["error"]["message"], json!(local));

    assert_eq!(crate::validate_tool_call("get_scene", None), Ok(()));
}
