import threading, time, webbrowser, subprocess, sys

def start_server():
    from app.main import app
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

if __name__ == "__main__":
    t = threading.Thread(target=start_server, daemon=True)
    t.start()
    time.sleep(2)
    try:
        import webview
        webview.create_window("ViralClip AI", "http://127.0.0.1:8000", width=1440, height=920)
        webview.start()
    except ImportError:
        print("Install pywebview with: pip install pywebview")
        webbrowser.open("http://127.0.0.1:8000")
        t.join()
