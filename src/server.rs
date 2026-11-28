//! Zero-dependency HTTP/1.1 static & JSON API server backed by `std::net::TcpListener`.

use crate::ffi::{json_escape, LexEngine};
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_CONCURRENT_CONNS: usize = 16;

struct ConnGuard(Arc<AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn serve(addr: &str, root_dir: PathBuf) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let engine = Arc::new(Mutex::new(LexEngine::new()));
    let active_conns = Arc::new(AtomicUsize::new(0));
    println!("LEX server listening on http://{addr}");
    println!("  Web UI:     http://{addr}/");
    println!("  API routes: POST /api/decode, /api/heat, /api/layout, /api/bench, /api/disambig");

    for stream in listener.incoming() {
        match stream {
            Ok(mut sock) => {
                if active_conns.load(Ordering::Relaxed) >= MAX_CONCURRENT_CONNS {
                    let _ = send_response(&mut sock, "503 Service Unavailable", "text/plain", b"busy");
                    continue;
                }
                active_conns.fetch_add(1, Ordering::Relaxed);
                let guard = ConnGuard(Arc::clone(&active_conns));
                let eng = Arc::clone(&engine);
                let root = root_dir.clone();
                thread::spawn(move || {
                    let _guard = guard;
                    let _ = handle_client(sock, &eng, &root);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

fn handle_client(
    mut sock: TcpStream,
    engine: &Mutex<LexEngine>,
    root_dir: &Path,
) -> std::io::Result<()> {
    let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(5)));

    let mut raw_buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 2048];
    let mut header_end = None;

    while header_end.is_none() {
        let n = sock.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        raw_buf.extend_from_slice(&chunk[..n]);
        if raw_buf.len() > 65536 {
            return send_response(&mut sock, "413 Payload Too Large", "text/plain", b"too large");
        }
        header_end = find_subslice(&raw_buf, b"\r\n\r\n");
    }

    let hdr_end = header_end.unwrap();
    let (method, path, content_len, chunked) = {
        let header_str = String::from_utf8_lossy(&raw_buf[..hdr_end]);
        let mut lines = header_str.split("\r\n");
        let request_line = lines.next().unwrap_or("");
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let target = parts.next().unwrap_or("/");
        let path = target.split('?').next().unwrap_or("/").to_string();

        let mut cl = 0usize;
        let mut is_chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    if let Ok(parsed) = v.trim().parse::<usize>() {
                        cl = parsed;
                    }
                } else if k.eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                }
            }
        }
        (method, path, cl.min(256 * 1024), is_chunked)
    };

    if chunked {
        return send_response(&mut sock, "501 Not Implemented", "text/plain", b"chunked unsupported");
    }

    let body_start = hdr_end + 4;
    while raw_buf.len() < body_start + content_len {
        let n = sock.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        raw_buf.extend_from_slice(&chunk[..n]);
    }
    let body_end = (body_start + content_len).min(raw_buf.len());
    let body = String::from_utf8_lossy(&raw_buf[body_start..body_end]);

    if method == "OPTIONS" {
        return send_response(&mut sock, "204 No Content", "text/plain", b"");
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/api/health") => {
            send_response(&mut sock, "200 OK", "application/json", br#"{"ok":true,"engine":"lex-flow"}"#)
        }
        ("POST", "/api/decode") => {
            let text = extract_top_json_str(&body, "text").unwrap_or_default();
            let learn = extract_top_json_bool(&body, "learn").unwrap_or(true);
            let mut guard = engine.lock().unwrap_or_else(|e| e.into_inner());
            let res = guard.decode_line(&text, learn);
            send_response(&mut sock, "200 OK", "application/json", res.to_json().as_bytes())
        }
        ("POST", "/api/heat") => {
            let ctx = extract_top_json_str(&body, "ctx").unwrap_or_default();
            let guard = engine.lock().unwrap_or_else(|e| e.into_inner());
            let keys = guard.next_key_heat(&ctx);
            let mut json = String::from("{\"keys\":[");
            for (i, hk) in keys.iter().enumerate() {
                if i > 0 {
                    json.push(',');
                }
                let _ = write!(
                    json,
                    "{{\"key\":{},\"prob\":{:.5},\"bits\":{:.3}}}",
                    json_escape(&hk.key.to_string()),
                    hk.prob,
                    hk.bits
                );
            }
            json.push_str("]}");
            send_response(&mut sock, "200 OK", "application/json", json.as_bytes())
        }
        ("POST", "/api/layout") | ("GET", "/api/layout") => {
            let iters = extract_top_json_u32(&body, "iters").unwrap_or(8000).clamp(100, 20_000);
            let cmp = {
                let guard = engine.lock().unwrap_or_else(|e| e.into_inner());
                guard.compare_layouts(iters, 0x9E37_79B9_7F4A_7C15)
            };
            send_response(&mut sock, "200 OK", "application/json", cmp.to_json().as_bytes())
        }
        ("POST", "/api/bench") | ("GET", "/api/bench") => {
            let mut bench_eng = LexEngine::new();
            let report = bench_eng.eval_corpus(None, 0x517C_C1B7_2722_0A95);
            send_response(&mut sock, "200 OK", "application/json", report.to_json().as_bytes())
        }
        ("POST", "/api/disambig") | ("GET", "/api/disambig") => {
            let report = LexEngine::eval_disambig();
            send_response(&mut sock, "200 OK", "application/json", report.to_json().as_bytes())
        }
        ("GET" | "HEAD", _) => serve_static(&mut sock, root_dir, &path, method == "HEAD"),
        _ => send_response(&mut sock, "404 Not Found", "text/plain", b"not found"),
    }
}

fn serve_static(
    sock: &mut TcpStream,
    root_dir: &Path,
    req_path: &str,
    head_only: bool,
) -> std::io::Result<()> {
    let rel = req_path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if rel.contains("..") || rel.contains('\\') || rel.starts_with('.') {
        return send_response(sock, "403 Forbidden", "text/plain", b"forbidden");
    }

    // Strict allowlist: ONLY `web/` static UI assets and `build/lex_core.wasm` (canonicalized).
    let candidate = if rel == "lex_core.wasm" || rel == "build/lex_core.wasm" {
        let wasm_dir = match fs::canonicalize(root_dir.join("build")) {
            Ok(d) => d,
            Err(_) => return send_response(sock, "404 Not Found", "text/plain", b"not found"),
        };
        match fs::canonicalize(wasm_dir.join("lex_core.wasm")) {
            Ok(p) if p.starts_with(&wasm_dir) => p,
            _ => return send_response(sock, "404 Not Found", "text/plain", b"not found"),
        }
    } else {
        let web_dir = match fs::canonicalize(root_dir.join("web")) {
            Ok(d) => d,
            Err(_) => return send_response(sock, "404 Not Found", "text/plain", b"not found"),
        };
        match fs::canonicalize(web_dir.join(rel)) {
            Ok(p) if p.starts_with(&web_dir) && p.is_file() => p,
            Ok(_) => return send_response(sock, "403 Forbidden", "text/plain", b"forbidden"),
            Err(_) => return send_response(sock, "404 Not Found", "text/plain", b"not found"),
        }
    };

    let bytes = match fs::read(&candidate) {
        Ok(b) => b,
        Err(_) => return send_response(sock, "404 Not Found", "text/plain", b"not found"),
    };

    let mime = match candidate.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("json") => "application/json",
        _ => "application/octet-stream",
    };

    if head_only {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            bytes.len()
        );
        sock.write_all(header.as_bytes())?;
        return sock.flush();
    }
    send_response(sock, "200 OK", mime, &bytes)
}

fn send_response(sock: &mut TcpStream, status: &str, mime: &str, body: &[u8]) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    sock.write_all(header.as_bytes())?;
    sock.write_all(body)?;
    sock.flush()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Top-level JSON object field finder ignoring keys embedded inside string values or nested objects.
fn find_top_json_value<'a>(json: &'a str, target_key: &str) -> Option<&'a str> {
    let b = json.as_bytes();
    let mut i = 0usize;
    let n = b.len();
    while i < n && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= n || b[i] != b'{' {
        return None;
    }
    i += 1;
    let mut depth = 1usize;

    while i < n && depth > 0 {
        while i < n && (b[i].is_ascii_whitespace() || b[i] == b',') {
            i += 1;
        }
        if i >= n {
            break;
        }
        if b[i] == b'}' {
            depth -= 1;
            i += 1;
            continue;
        }
        if b[i] == b'"' && depth == 1 {
            let (key, next_i) = parse_json_str_at(&json[i..])?;
            i += next_i;
            while i < n && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < n && b[i] == b':' {
                i += 1;
                while i < n && b[i].is_ascii_whitespace() {
                    i += 1;
                }
                if key == target_key {
                    return Some(&json[i..]);
                }
                i += skip_json_value(&json[i..])?;
                continue;
            }
        }
        match b[i] {
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b'"' => {
                let (_, adv) = parse_json_str_at(&json[i..])?;
                i += adv;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_json_str_at(s: &str) -> Option<(String, usize)> {
    let mut chars = s.char_indices();
    let (_, first) = chars.next()?;
    if first != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some((idx, c)) = chars.next() {
        match c {
            '"' => return Some((out, idx + 1)),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let (_, h) = chars.next()?;
                            let d = h.to_digit(16)?;
                            code = (code << 4) | d;
                        }
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn skip_json_value(s: &str) -> Option<usize> {
    let s_trim = s.trim_start();
    let leading = s.len() - s_trim.len();
    let b = s_trim.as_bytes();
    if b.is_empty() {
        return None;
    }
    if b[0] == b'"' {
        let (_, adv) = parse_json_str_at(s_trim)?;
        return Some(leading + adv);
    }
    if b[0] == b'{' || b[0] == b'[' {
        let mut depth = 0usize;
        let mut i = 0usize;
        while i < b.len() {
            match b[i] {
                b'"' => {
                    let (_, adv) = parse_json_str_at(&s_trim[i..])?;
                    i += adv;
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(leading + i + 1);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        return None;
    }
    let end = b
        .iter()
        .position(|&c| matches!(c, b',' | b'}' | b']') || c.is_ascii_whitespace())
        .unwrap_or(b.len());
    Some(leading + end)
}

fn extract_top_json_str(json: &str, key: &str) -> Option<String> {
    let val = find_top_json_value(json, key)?;
    let (s, _) = parse_json_str_at(val)?;
    Some(s)
}

fn extract_top_json_bool(json: &str, key: &str) -> Option<bool> {
    let val = find_top_json_value(json, key)?;
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_top_json_u32(json: &str, key: &str) -> Option<u32> {
    let val = find_top_json_value(json, key)?;
    let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}
