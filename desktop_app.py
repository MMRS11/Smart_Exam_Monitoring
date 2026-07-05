"""
Smart Exam Monitoring — Desktop App
Lazy model load | Approval queue | Works with Tapo C500
"""

import os
import queue
import sys
import threading
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tkinter as tk
from tkinter import ttk

import config
from modules.network import get_local_ip


class ApprovalDialog(tk.Toplevel):
    def __init__(self, parent, incident: dict, on_done):
        super().__init__(parent)
        self.on_done = on_done
        self.title("Incident Approval")
        self.geometry("460x480")
        self.configure(bg="#1a1a2e")
        self.resizable(False, False)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._reject)

        tk.Label(
            self, text="CHEATING INCIDENT",
            font=("Segoe UI", 13, "bold"), fg="#ef4444", bg="#1a1a2e",
        ).pack(pady=(14, 2))
        tk.Label(
            self, text=f"ID {incident['id']} — Approve to file report",
            font=("Segoe UI", 9), fg="#94a3b8", bg="#1a1a2e",
        ).pack()

        box = tk.Frame(self, bg="#16213e", padx=14, pady=10)
        box.pack(fill="both", expand=True, padx=14, pady=10)

        txt = tk.Text(
            box, wrap="word", font=("Consolas", 10),
            bg="#0f0f23", fg="#e2e8f0", height=16, relief="flat",
        )
        txt.pack(fill="both", expand=True)
        for b in incident.get("summary_bullets", []):
            txt.insert("end", f"  •  {b}\n")
        txt.config(state="disabled")

        btns = tk.Frame(self, bg="#1a1a2e")
        btns.pack(pady=10)
        tk.Button(
            btns, text="APPROVE", bg="#059669", fg="white", relief="flat",
            padx=14, pady=7, command=self._approve,
        ).pack(side="left", padx=6)
        tk.Button(
            btns, text="REJECT (no save)", bg="#475569", fg="white", relief="flat",
            padx=14, pady=7, command=self._reject,
        ).pack(side="left", padx=6)

    def _approve(self):
        self.on_done(True)
        self.destroy()

    def _reject(self):
        self.on_done(False)
        self.destroy()


class DesktopApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Smart Exam Monitor")
        self.root.geometry("440x340")
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._approval_queue: queue.Queue = queue.Queue()
        self._dialog_open = False
        self._shared_state = None
        self._monitor = None

        self._build_ui()
        threading.Thread(target=self._boot_monitor, daemon=True).start()
        self.root.after(600, self._poll_approvals)

    def _build_ui(self):
        tk.Label(
            self.root, text="Smart Exam Monitoring",
            font=("Segoe UI", 14, "bold"), fg="#60a5fa", bg="#0f172a",
        ).pack(pady=(16, 4))
        tk.Label(
            self.root, text=f"Camera: {config.CAMERA_MODEL} (NOT C200)",
            font=("Segoe UI", 9), fg="#64748b", bg="#0f172a",
        ).pack()

        self.mobile_lbl = tk.Label(
            self.root, text="Mobile URL: loading...",
            font=("Segoe UI", 9), fg="#60a5fa", bg="#0f172a", wraplength=420,
            cursor="hand2",
        )
        self.mobile_lbl.pack(pady=4)
        self.mobile_lbl.bind("<Button-1>", lambda e: self._open_dashboard())

        self.status_lbl = tk.Label(
            self.root, text="Loading AI models...",
            font=("Segoe UI", 10), fg="#fbbf24", bg="#0f172a",
        )
        self.status_lbl.pack(pady=8)

        self.dist_lbl = tk.Label(
            self.root, text="Disturbances: —",
            font=("Segoe UI", 9), fg="#94a3b8", bg="#0f172a", wraplength=400,
        )
        self.dist_lbl.pack(pady=4)

        tk.Button(
            self.root, text="Open on Phone / Browser",
            bg="#3b82f6", fg="white", relief="flat", padx=12, pady=6,
            command=self._open_dashboard,
        ).pack(pady=6)

        tk.Label(
            self.root,
            text="Monitoring never stops.\nAll disturbances detected continuously.",
            font=("Segoe UI", 8), fg="#64748b", bg="#0f172a",
        ).pack(pady=6)

        self.progress = ttk.Progressbar(self.root, mode="indeterminate")
        self.progress.pack(fill="x", padx=24, pady=8)
        self.progress.start(10)

    def _boot_monitor(self):
        try:
            from exam_monitor import app, shared_state, start_monitor_thread
            self._shared_state = shared_state
            start_monitor_thread(show_window=False)
            self.root.after(0, lambda: self.status_lbl.config(
                text="Monitoring active — Tapo C500", fg="#22c55e"
            ))
            self.root.after(0, self._update_mobile_label)
            self.root.after(0, self._open_dashboard)
            app.run(
                host=config.FLASK_HOST, port=config.FLASK_PORT,
                threaded=True, use_reloader=False,
            )
        except Exception as e:
            self.root.after(0, lambda: self.status_lbl.config(
                text=f"Error: {e}", fg="#ef4444"
            ))

    def _open_dashboard(self):
        ip = get_local_ip()
        url = f"http://{ip}:{config.FLASK_PORT}"
        webbrowser.open(url)

    def _update_mobile_label(self):
        ip = get_local_ip()
        port = config.FLASK_PORT
        self.mobile_lbl.config(
            text=f"Phone: http://{ip}:{port}\n(same WiFi — tap to open)"
        )

    def _poll_approvals(self):
        if not self._dialog_open:
            try:
                from exam_monitor import monitor
                self._monitor = monitor
                if monitor:
                    inc = monitor.incidents.pending_queue.get_nowait()
                    self._dialog_open = True
                    ApprovalDialog(
                        self.root, inc,
                        lambda ok, i=inc: self._finish(i, ok),
                    )
            except queue.Empty:
                pass
            except Exception:
                pass

        if self._shared_state:
            with self._shared_state.lock:
                dist = self._shared_state.active_disturbances
                score = self._shared_state.score
            txt = ", ".join(dist) if dist else "None"
            self.dist_lbl.config(text=f"Live: {txt}  |  Score: {score:.0f}%")

        self.root.after(400, self._poll_approvals)

    def _finish(self, incident, approved):
        from exam_monitor import monitor
        sid = incident["id"]
        if monitor:
            if approved:
                monitor.scorer.apply_violation(incident["violation_type"])
                result = monitor.incidents.approve(sid, reviewer="Proctor")
                if result:
                    monitor._add_alert(
                        f"Filed: {incident['label']}",
                        result["report_path"],
                        monitor.scorer.get_score(),
                    )
            else:
                monitor.incidents.reject(sid)
        self._dialog_open = False

    def _on_close(self):
        try:
            from exam_monitor import monitor
            if monitor:
                monitor.stop()
        except Exception:
            pass
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    DesktopApp().run()
