"""
Serial link to the two alert stations.

One ASCII line is written to each connected board after every prediction:

    STAGE:MCI;CONF:0.71\\n

A missing or busy port is recorded in the status and does not stop the server.
"""
import threading
import time

import config

try:
    import serial                       # provided by the pyserial package
    _PYSERIAL = True
except Exception:
    _PYSERIAL = False


class Board:
    def __init__(self, name, port):
        self.name = name
        self.port = port
        self.ser = None
        self.status = "disabled" if not port else "not opened"
        self._lock = threading.Lock()   # one writer at a time
        if port:
            self.open()

    def open(self):
        if not _PYSERIAL:
            self.status = "pyserial not installed"
            return
        try:
            self.ser = serial.Serial(self.port, config.SERIAL_BAUD, timeout=1)
            time.sleep(2.0)             # the board resets when the port opens
            self.status = "connected"
        except Exception as error:
            self.ser = None
            self.status = f"error: {error}"

    def send(self, line):
        if not self.ser:
            return False
        try:
            with self._lock:
                self.ser.write(line.encode("ascii"))
            return True
        except Exception as error:
            self.status = f"write error: {error}"
            return False

    def close(self):
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass


class SerialBridge:
    def __init__(self):
        self.mega1 = Board("Local indicator", config.MEGA1_PORT)
        self.mega2 = Board("Caregiver alert", config.MEGA2_PORT)

    def send(self, stage, confidence):
        line = f"STAGE:{stage};CONF:{confidence:.2f}\n"
        return {"mega1": self.mega1.send(line), "mega2": self.mega2.send(line)}

    def status(self):
        return {key: {"port": board.port or "-", "status": board.status}
                for key, board in (("mega1", self.mega1),
                                   ("mega2", self.mega2))}

    def close(self):
        self.mega1.close()
        self.mega2.close()
