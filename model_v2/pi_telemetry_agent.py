# pi_telemetry_agent.py  (Run on each worker Pi 5: python3 pi_telemetry_agent.py)
import json
import re
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
import psutil


def read_rpi5_pmic_watts() -> float:
    """Reads Raspberry Pi 5 onboard PMIC ADC rails and sums V * I in Watts."""
    try:
        out = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True, timeout=1.0)
        currents, volts = {}, {}
        for line in out.splitlines():
            m_a = re.match(r"^\s*([A-Za-z0-9_]+)_A\s+current\(\d+\)=([0-9.]+)A", line)
            m_v = re.match(r"^\s*([A-Za-z0-9_]+)_V\s+volt\(\d+\)=([0-9.]+)V", line)
            if m_a:
                currents[m_a.group(1)] = float(m_a.group(2))
            elif m_v:
                volts[m_v.group(1)] = float(m_v.group(2))

        pmic_w = sum(currents[r] * volts[r] for r in currents if r in volts)
        # Standard linear calibration accounting for regulator losses (~1.145x + 0.59W)
        return round(pmic_w * 1.1451 + 0.5879, 4)
    except Exception:
        # Fallback estimation from CPU % if vcgencmd is unavailable
        cpu = psutil.cpu_percent(interval=None) / 100.0
        return round(2.5 + 7.5 * cpu, 4)


def read_soc_temp() -> float:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=1.0)
        m = re.search(r"temp=([0-9.]+)'C", out)
        return float(m.group(1)) if m else 0.0
    except Exception:
        return 0.0


class TelemetryHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics":
            vm = psutil.virtual_memory()
            payload = {
                "power_watts": read_rpi5_pmic_watts(),
                "cpu_percent": psutil.cpu_percent(interval=None),
                "mem_used_mb": round(vm.used / (1024 * 1024), 2),
                "mem_percent": vm.percent,
                "temp_c": read_soc_temp(),
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return  # suppress HTTP stdout noise


if __name__ == "__main__":
    psutil.cpu_percent(interval=None)
    server = HTTPServer(("0.0.0.0", 9101), TelemetryHandler)
    print("RPi5 Telemetry Agent listening on :9101")
    server.serve_forever()